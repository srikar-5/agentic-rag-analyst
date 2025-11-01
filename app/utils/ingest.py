from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
import os

# Define paths for data and ChromaDB
DATA_DIR = "data"
CHROMA_DB_DIR = "chroma_db"

def ingest_documents():
    # Initialize the DirectoryLoader to load .txt files using TextLoader (no unstructured dependency)
    loader = DirectoryLoader(
        DATA_DIR,
        glob="**/*.txt",
        loader_cls=TextLoader,
        show_progress=True,
        use_multithreading=True,
    )
    documents = loader.load()

    # Initialize text splitter
    text_splitter = CharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        is_separator_regex=False,
    )

    # Split documents into chunks
    document_chunks = text_splitter.split_documents(documents)

    # Initialize the embedding model
    embedding_model = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

    # Create and persist the Chroma vector store
    vectordb = Chroma.from_documents(
        documents=document_chunks,
        embedding=embedding_model,
        persist_directory=CHROMA_DB_DIR
    )
    
    # Persist the database
    vectordb.persist()
    return len(document_chunks)

if __name__ == "__main__":
    # Create directories if they don't exist
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(CHROMA_DB_DIR, exist_ok=True)
    
    # Run ingestion
    num_chunks = ingest_documents()
    print(f"✅ Ingestion complete! Processed {num_chunks} document chunks.")
