from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.utilities.tavily_search import TavilySearchAPIWrapper
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Define ChromaDB directory (matching ingest.py)
CHROMA_DB_DIR = "chroma_db"

def retrieve_from_local_db(query: str) -> str:
    # Initialize the embedding model (same as in ingest.py)
    embedding_model = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # Load the persistent ChromaDB
    vectordb = Chroma(
        persist_directory=CHROMA_DB_DIR,
        embedding_function=embedding_model
    )
    
    # Perform similarity search
    results = vectordb.similarity_search(query, k=3)  # Get top 3 most relevant documents
    
    # Format results into a single string
    formatted_results = "\n\n".join([
        f"Document {i+1}:\n{doc.page_content}"
        for i, doc in enumerate(results)
    ])
    
    return formatted_results if formatted_results else "No relevant documents found."

def retrieve_from_web(query: str) -> str:
    # Initialize Tavily search wrapper
    search = TavilySearchAPIWrapper()
    
    # Perform web search
    results = search.results(query)
    
    # Format results into a single string
    formatted_results = "\n\n".join([
        f"Source: {result['title']}\n"
        f"URL: {result['url']}\n"
        f"Content: {result['content']}"
        for result in results
    ])
    
    return formatted_results if formatted_results else "No web results found."
