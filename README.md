# Agentic RAG Analyst

An intelligent Retrieval-Augmented Generation (RAG) system powered by Google Gemini that combines local document retrieval with web search capabilities through an agentic reasoning loop.

## Features

- 🤖 **Agentic Reasoning**: Step-by-step thought process visible in real-time
- 📚 **Local Document Search**: ChromaDB-powered vector search over ingested documents
- 🌐 **Web Search**: Tavily API integration for real-time web information
- ⚡ **Streaming Responses**: NDJSON streaming for live updates
- 🎯 **Smart Tool Selection**: Agent autonomously chooses between local docs and web search
- 💬 **Interactive UI**: Clean web interface to watch the agent think and act

## Tech Stack

- **Backend**: FastAPI with async streaming
- **LLM**: Google Gemini (gemini-2.5-flash)
- **Vector DB**: ChromaDB with sentence-transformers embeddings
- **Search**: Tavily Search API
- **Frontend**: Vanilla JavaScript with streaming fetch

## Setup

### Prerequisites

- Python 3.9+ (Python 3.10+ recommended)
- Google AI API Key ([Get one here](https://makersuite.google.com/app/apikey))
- Tavily API Key (optional, for web search - [Get one here](https://tavily.com))

### Installation

1. Clone the repository:
```bash
git clone https://github.com/YOUR_USERNAME/agentic-rag-analyst.git
cd agentic-rag-analyst
```

2. Create and activate a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Create a `.env` file in the project root:
```bash
GOOGLE_API_KEY=your_google_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here  # Optional
GOOGLE_GENAI_MODEL=gemini-2.5-flash       # Optional, defaults to gemini-2.5-flash
```

### Ingest Documents (Optional)

Place your documents in a `docs/` folder and run:
```bash
python app/utils/ingest.py
```

This creates a ChromaDB vector store that the agent can search.

## Usage

### Start the Server

```bash
uvicorn app.main:app --reload --port 8000 --env-file .env
```

The server will start on http://127.0.0.1:8000

### Access the UI

Open your browser and navigate to:
```
http://127.0.0.1:8000/
```

Type a question and watch the agent:
1. **Think** about what to do
2. **Act** by calling tools (local_db or web_search)
3. **Observe** the results
4. **Repeat** until it has enough information
5. **Answer** with a final response

### API Endpoints

- `GET /` - Redirects to the web UI
- `GET /health` - Health check with current model info
- `POST /ask` - Streaming endpoint for queries
  ```bash
  curl -N -H 'Content-Type: application/json' \
    -d '{"query":"What is machine learning?"}' \
    http://127.0.0.1:8000/ask
  ```

## Project Structure

```
agentic-rag-analyst/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI app with routes
│   ├── core/
│   │   ├── __init__.py
│   │   ├── agent.py         # Agent reasoning loop
│   │   └── retriever.py     # Tool implementations
│   └── utils/
│       ├── __init__.py
│       └── ingest.py        # Document ingestion script
├── static/
│   ├── index.html           # Web UI
│   ├── script.js            # Frontend logic
│   └── style.css            # Styles
├── requirements.txt         # Python dependencies
├── .env                     # Environment variables (not in git)
└── .gitignore
```

## How It Works

The agent uses a reasoning loop inspired by ReAct (Reasoning + Acting):

1. **LLM Call**: Given the user query and history, the LLM thinks about what to do next
2. **Parse**: Extract the thought and action (which tool to call with what arguments)
3. **Execute**: Run the selected tool (local_db or web_search)
4. **Observe**: Capture the tool output as an observation
5. **Repeat**: Add to history and loop until the agent decides it has enough info
6. **Final Answer**: When ready, the agent returns a final answer

All steps are streamed to the client in real-time as NDJSON.

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `GOOGLE_API_KEY` | Yes | - | Google AI API key for Gemini |
| `TAVILY_API_KEY` | No | - | Tavily API key for web search |
| `GOOGLE_GENAI_MODEL` | No | `gemini-2.5-flash` | Gemini model to use |

## Troubleshooting

### LibreSSL Warning
If you see warnings about LibreSSL on macOS, they're non-blocking. To silence them, upgrade to Python 3.10+.

### Python 3.9 EOL Warning
Python 3.9 is past end-of-life. Upgrade to Python 3.10+ for better support and fewer warnings.

### Network Errors in UI
- Ensure the server is running on the same port you're accessing in the browser
- Check the browser DevTools → Console and Network tabs for detailed error messages
- Hard refresh the page (Cmd+Shift+R on Mac, Ctrl+Shift+R on Windows/Linux)

## Contributing

Contributions are welcome! Feel free to open issues or submit pull requests.

## License

MIT License - feel free to use this project for learning and commercial purposes.

## Acknowledgments

- Built with [LangChain](https://github.com/langchain-ai/langchain)
- Powered by [Google Gemini](https://ai.google.dev/)
- Vector search by [ChromaDB](https://www.trychroma.com/)
- Web search by [Tavily](https://tavily.com/)
