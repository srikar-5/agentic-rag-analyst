from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from app.core.agent import AgentExecutor, tools
import json
import asyncio
from fastapi.responses import JSONResponse

# Initialize the FastAPI app
app = FastAPI()

# Initialize an instance of the AgentExecutor with the tools
agent_executor = AgentExecutor(tools=tools)

# Mount the 'static' directory to serve the frontend files
app.mount("/static", StaticFiles(directory="static"), name="static")


# Root route - redirect to the UI
@app.get("/")
async def root():
    return RedirectResponse(url="/static/index.html")


# Async generator function to stream agent response
async def stream_agent_response(query: str):
    """Iterate through the agent results and format as JSON strings with newlines.

    Always yields NDJSON and never raises out of the generator to avoid client-side
    'network error' disconnections.
    """
    try:
        # Emit a one-time info to confirm server code version
        yield json.dumps({"info": "server-stream-start"}) + "\n"
        async for item in agent_executor.run(query):
            # Format each step as a JSON string with a newline
            yield json.dumps(item) + "\n"
            # Add a small sleep to simulate streaming
            await asyncio.sleep(0.05)
    except Exception as e:
        # Ensure the client gets an error message rather than a broken stream
        yield json.dumps({"error": f"stream failed: {e}"}) + "\n"


@app.get("/health")
async def health():
    return JSONResponse({
        "status": "ok",
        "model": getattr(agent_executor, "model_name", None)
    })


# POST endpoint at '/ask'
@app.post("/ask")
async def ask(request: Request):
    # Validate payload
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    query = (body.get("query") or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="Missing 'query' field")

    # Stream as NDJSON with headers that encourage immediate flushing
    headers = {
        "Content-Type": "application/x-ndjson; charset=utf-8",
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        # Disable proxy buffering where applicable (nginx etc.)
        "X-Accel-Buffering": "no",
    }
    return StreamingResponse(stream_agent_response(query), media_type="application/x-ndjson", headers=headers)
