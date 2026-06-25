import streamlit as st
import os
import tempfile
from dotenv import load_dotenv

# Load internal modules
from src.document_processor import process_document
from src.vector_store import get_vector_store, load_existing_vector_store
from src.rag_chain import build_rag_chain

# Load environment variables
load_dotenv()

st.set_page_config(page_title="Advanced RAG System", page_icon="🤖", layout="wide")

st.title("🤖 Advanced RAG Chatbot")
st.markdown("Upload your PDF documents and chat with them using Local Vector Databases and LLMs.")

# --- Sidebar Configuration ---
with st.sidebar:
    st.header("⚙️ Configuration")
    use_openai = st.toggle("Use OpenAI (Requires API Key)", value=True)
    
    if use_openai:
        api_key = st.text_input("OpenAI API Key", type="password")
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
    else:
        st.info("Using Open-Source HuggingFace Models (Free)")
        hf_token = st.text_input("HuggingFace Token (Optional)", type="password")
        if hf_token:
            os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token

    st.divider()
    
    st.header("📄 Upload Document")
    uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])
    
    if st.button("Process Document"):
        if uploaded_file is not None:
            with st.spinner("Processing PDF and building Vector Store..."):
                # Save uploaded file temporarily
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_path = tmp_file.name
                
                # RAG Pipeline Execution
                chunks = process_document(tmp_path)
                vector_store = get_vector_store(chunks, use_openai=use_openai)
                st.session_state.vector_store = vector_store
                
                # Cleanup temp file
                os.unlink(tmp_path)
                st.success("Document processed successfully! You can now chat.")
        else:
            st.error("Please upload a PDF file first.")

# --- Chat Interface ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Top bar actions
col1, col2 = st.columns([8, 1])
with col2:
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
if prompt := st.chat_input("Ask a question about your document..."):
    # Add user message to state and display
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate AI response
    with st.chat_message("assistant"):
        if "vector_store" in st.session_state:
            with st.spinner("🧠 Scanning documents..."):
                chain = build_rag_chain(st.session_state.vector_store, use_openai=use_openai)
                response = chain.invoke({"question": prompt})
                answer = response["answer"]
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
        else:
            st.warning("⚠️ Please upload and process a document in the sidebar first.")

