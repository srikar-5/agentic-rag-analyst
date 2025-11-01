# In app/core/agent.py
from app.core.retriever import retrieve_from_local_db, retrieve_from_web
from typing import List, Dict, Callable, Any
import os
import asyncio
import json
import re

from langchain_google_genai import ChatGoogleGenerativeAI


class Tool:
    def __init__(self, name: str, description: str, func: Callable):
        self.name = name
        self.description = description
        self.func = func


class AgentExecutor:
    def __init__(self, tools: List[Any]):
        """Create an agent executor.

        tools: list of dict or Tool objects with 'name', 'description', and 'func'
        """
        self.tools = tools
        # Initialize LLM with configurable model; avoid '-latest' alias to prevent 404s
        # Default to 'gemini-pro' for broad compatibility with older v1beta clients.
        configured_model = os.getenv("GOOGLE_GENAI_MODEL", "gemini-2.5-flash").strip()
        # Guardrail: avoid 1.5 models on v1beta by coercing to a widely supported 2.5 flash
        if "1.5" in configured_model:
            configured_model = "gemini-2.5-flash"
        self.model_name = configured_model
        self.llm = ChatGoogleGenerativeAI(model=self.model_name)
        # Internal flag to allow a one-time fallback if the configured model 404s
        self._model_fallback_done = False

    def _format_prompt(self, query: str, history: List[str]) -> str:
        """Construct a prompt for the LLM.

        The prompt includes:
        - the user's query
        - a list of available tools (name + description)
        - the conversation history (thought/action/observation steps)
        - explicit instructions to respond with a 'Thought:' and an 'Action:'
          where Action must be a JSON object like: {"tool": "tool_name", "args": {"query": "search_query"}}
        """
        tools_desc_lines = []
        for t in self.tools:
            if isinstance(t, dict):
                name = t.get("name")
                desc = t.get("description", "")
            else:
                name = getattr(t, "name", None)
                desc = getattr(t, "description", "")
            tools_desc_lines.append(f"- {name}: {desc}")

        history_text = "\n".join(history) if history else "None"

        prompt = (
            "You are an autonomous reasoning agent. Use the available tools when needed.\n\n"
            f"User query: {query}\n\n"
            "Available tools:\n"
            + "\n".join(tools_desc_lines)
            + "\n\n"
            "Conversation history (previous Thought/Action/Observation entries):\n"
            + history_text
            + "\n\n"
            "When you respond, follow this exact format:\n"
            "Thought: <your internal reasoning about what to do next>\n"
            "Action: <a single JSON object describing the action to take>\n"
            "The JSON must look like: {\"tool\": \"tool_name\", \"args\": { ... }}\n"
            "If you have the final answer and no further tools are needed, set\n"
            "Action: {\"tool\": \"final_answer\", \"args\": {\"answer\": \"...\"}}\n"
            "Only provide the Thought and Action sections in your output. Do not add any other prose."
        )

        return prompt

    def _parse_llm_output(self, llm_output: str) -> Dict[str, Any]:
        """Parse LLM output to extract 'Thought' and the JSON 'Action'.

        Returns: {"thought": str, "action": dict}
        """
        # Normalize line endings
        text = llm_output.strip()

        # Extract Thought
        thought_match = re.search(r"Thought:\s*(.*?)\nAction:", text, flags=re.DOTALL | re.IGNORECASE)
        if thought_match:
            thought = thought_match.group(1).strip()
        else:
            # Try fallback: look for 'Thought:' and take rest until end or 'Action:'
            m = re.search(r"Thought:\s*(.*)", text, flags=re.DOTALL | re.IGNORECASE)
            thought = m.group(1).strip() if m else ""

        # Extract JSON after 'Action:' using brace matching to be robust
        action = {}
        action_idx = text.lower().find("action:")
        if action_idx != -1:
            after_action = text[action_idx + len("action:"):].strip()
            # find first '{'
            first_brace = after_action.find("{")
            if first_brace != -1:
                json_start = first_brace
                depth = 0
                for i, ch in enumerate(after_action[json_start:], start=json_start):
                    if ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            json_text = after_action[json_start:i + 1]
                            try:
                                action = json.loads(json_text)
                            except Exception:
                                action = {"tool": "parse_error", "args": {"raw": after_action}}
                            break
        else:
            action = {"tool": "parse_error", "args": {"raw": text}}

        return {"thought": thought, "action": action}

    async def _call_llm_async(self, prompt: str) -> str:
        """Call the (possibly synchronous) LLM in an async-friendly way."""
        loop = asyncio.get_running_loop()

        def _extract_text(res) -> str:
            """Normalize various LangChain/LLM return types to plain text."""
            # Direct string
            if isinstance(res, str):
                return res
            # AIMessage or similar with .content attribute
            content = getattr(res, "content", None)
            if content is not None:
                if isinstance(content, str):
                    return content
                # Some providers return a list of parts with .text/.content
                try:
                    parts = []
                    for part in content if isinstance(content, (list, tuple)) else [content]:
                        text = getattr(part, "text", None) or getattr(part, "content", None)
                        if text is None:
                            text = str(part)
                        parts.append(str(text))
                    return "\n".join(parts)
                except Exception:
                    return str(content)
            # Objects with .text
            text_attr = getattr(res, "text", None)
            if text_attr is not None:
                return text_attr if isinstance(text_attr, str) else str(text_attr)
            # dicts
            if isinstance(res, dict):
                if "text" in res:
                    return str(res["text"])
                if "content" in res:
                    return str(res["content"])
                try:
                    return json.dumps(res)
                except Exception:
                    return str(res)
            # generate() results often have .generations
            generations = getattr(res, "generations", None)
            if generations:
                try:
                    return generations[0][0].text
                except Exception:
                    return str(res)
            return str(res)

        def _sync_call():
            # Try several common call patterns for LangChain LLM wrappers
            if hasattr(self.llm, "invoke"):
                return _extract_text(self.llm.invoke(prompt))
            if hasattr(self.llm, "predict"):
                return _extract_text(self.llm.predict(prompt))
            if hasattr(self.llm, "__call__"):
                # Some LangChain models accept a single string and return a string
                return _extract_text(self.llm.__call__(prompt))
            # As a last resort, use generate
            if hasattr(self.llm, "generate"):
                # generate usually expects a list of messages; try a simple wrapper
                try:
                    res = self.llm.generate([prompt])
                    # extract text if present
                    return _extract_text(res)
                except Exception:
                    return str(res)
            raise RuntimeError("LLM has no known callable interface")

        return await loop.run_in_executor(None, _sync_call)

    async def run(self, query: str):
        """Async generator that runs the agent reasoning loop.

        Yields dicts for each step:
        - {'step': int, 'thought': str, 'action': dict}
        - {'observation': Any}
        - {'final_answer': str} when finished
        """
        history: List[str] = []

        # Emit a one-time info event with the configured model for debugging
        yield {"info": f"Using model '{self.model_name}'"}

        for step in range(5):
            prompt = self._format_prompt(query, history)
            try:
                llm_output = await self._call_llm_async(prompt)
            except Exception as e:
                # If the configured model is unsupported/404, try a safer fallback once
                msg = str(e)
                if (not self._model_fallback_done) and ("404" in msg or "not found" in msg.lower()):
                    # Prefer a widely supported model name on legacy clients
                    fallback = "gemini-2.5-flash"
                    if self.model_name != fallback:
                        self.model_name = fallback
                        self.llm = ChatGoogleGenerativeAI(model=self.model_name)
                        self._model_fallback_done = True
                        # Inform the client about the fallback, then retry this step
                        yield {"info": f"Model unsupported, falling back to '{fallback}'."}
                        try:
                            llm_output = await self._call_llm_async(prompt)
                        except Exception as e2:
                            yield {"error": f"LLM call failed after fallback: {e2}"}
                            return
                    else:
                        yield {"error": f"LLM call failed: {e}"}
                        return
                else:
                    yield {"error": f"LLM call failed: {e}"}
                    return

            parsed = self._parse_llm_output(llm_output)
            thought = parsed.get("thought", "")
            action = parsed.get("action", {})

            yield {"step": step + 1, "thought": thought, "action": action}

            tool_name = action.get("tool")
            if tool_name == "final_answer":
                final = action.get("args", {}).get("answer") if isinstance(action.get("args"), dict) else action.get("args")
                yield {"final_answer": final}
                break

            # Find tool
            selected_tool = None
            for t in self.tools:
                if isinstance(t, dict):
                    name = t.get("name")
                else:
                    name = getattr(t, "name", None)
                if name == tool_name:
                    selected_tool = t
                    break

            if selected_tool is None:
                observation = f"Tool '{tool_name}' not found."
                yield {"observation": observation}
                history.append(f"Thought: {thought}\nAction: {json.dumps(action)}\nObservation: {observation}")
                continue

            # Execute tool
            func = selected_tool["func"] if isinstance(selected_tool, dict) else getattr(selected_tool, "func", None)
            args = action.get("args", {}) or {}

            try:
                if asyncio.iscoroutinefunction(func):
                    observation = await func(**args)
                else:
                    loop = asyncio.get_running_loop()
                    observation = await loop.run_in_executor(None, lambda: func(**args))
            except Exception as e:
                observation = f"Tool execution error: {e}"


            yield {"observation": observation}

            # Append entry to history
            history.append(f"Thought: {thought}\nAction: {json.dumps(action)}\nObservation: {observation}")


# Define tools for the AgentExecutor
tools = [
    {
        "name": "local_db",
        "description": "Retrieve information from the local ChromaDB of ingested documents.",
        "func": retrieve_from_local_db,
    },
    {
        "name": "web_search",
        "description": "Search the web using TavilySearchAPIWrapper and return results.",
        "func": retrieve_from_web,
    },
]

