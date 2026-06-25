import os
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
import logging

logging.basicConfig(level=logging.INFO)

def get_vector_store(chunks, use_openai=True):
    """
    Initializes the ChromaDB vector store.
    Supports both OpenAI Embeddings (Premium) and HuggingFace (Open-Source/Free).
    """
    persist_directory = "./data/chroma_db"
    
    if use_openai and os.getenv("OPENAI_API_KEY"):
        logging.info("Initializing Vector Store with OpenAI Embeddings...")
        embeddings = OpenAIEmbeddings()
    else:
        logging.info("Initializing Vector Store with HuggingFace (Open-Source) Embeddings...")
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    
    return vector_store

def load_existing_vector_store(use_openai=True):
    """Loads an existing Chroma database from disk."""
    persist_directory = "./data/chroma_db"
    
    if not os.path.exists(persist_directory):
        return None
        
    if use_openai and os.getenv("OPENAI_API_KEY"):
        embeddings = OpenAIEmbeddings()
    else:
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        
    return Chroma(persist_directory=persist_directory, embedding_function=embeddings)
