import os
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import logging

logging.basicConfig(level=logging.INFO)

def process_document(file_path: str):
    """
    Loads a PDF document and splits it into manageable chunks for the Vector Database.
    """
    logging.info(f"Loading document: {file_path}")
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    
    # Split text into chunks to maintain context window limits
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    
    chunks = text_splitter.split_documents(documents)
    logging.info(f"Document split into {len(chunks)} chunks.")
    
    return chunks
