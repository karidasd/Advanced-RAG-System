<div align="center">
  <img src="assets/logo.png" alt="Advanced RAG Logo" width="200"/>
  <h1>Advanced RAG System (Chat with your PDF)</h1>
  <p><em>A Full-Stack Generative AI Chatbot using Retrieval-Augmented Generation (RAG).</em></p>
  
  ![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
  ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
  ![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
  ![OpenAI](https://img.shields.io/badge/OpenAI-412991?style=for-the-badge&logo=openai&logoColor=white)
  ![ChromaDB](https://img.shields.io/badge/ChromaDB-FF6B6B?style=for-the-badge&logo=database&logoColor=white)
</div>

---

## 📖 About The Project

This repository contains a **Full-Stack Generative AI** application built with Streamlit and LangChain. It allows users to upload any PDF document and chat with it in real-time using a Local Vector Database (ChromaDB). 

The system implements the **Retrieval-Augmented Generation (RAG)** architecture to completely eliminate LLM hallucinations by grounding the AI's answers strictly on the provided documents.

### 🔥 Enterprise-Grade Features
- **Dual LLM Support:** Easily toggle between Premium OpenAI (`gpt-4o-mini`) and Free Open-Source models (via HuggingFace).
- **Persistent Local Memory:** Chat history is maintained seamlessly within the Streamlit session state.
- **Dynamic Chunking:** Employs `RecursiveCharacterTextSplitter` for semantic document chunking.
- **Local Vector Store:** Uses ChromaDB embedded locally, requiring zero cloud database setup.

## 🏗️ Architecture (RAG Pipeline)

```mermaid
graph TD
    A[User Uploads PDF] -->|PyPDFLoader| B(Document Processor)
    B -->|Recursive Chunking| C(Text Chunks)
    C -->|Embeddings| D[(ChromaDB Vector Store)]
    
    E[User Asks Question] -->|Semantic Search| D
    D -->|Top-K Relevant Chunks| F[LangChain RAG Chain]
    E --> F
    F -->|Context + Prompt| G((LLM - OpenAI / HuggingFace))
    G -->|Grounded Answer| H[Streamlit Chat UI]
```

## 🚀 Getting Started

### 1. Installation
Clone the repository and install the dependencies:
```bash
git clone https://github.com/karidasd/Advanced-RAG-System.git
cd Advanced-RAG-System
pip install -r requirements.txt
```

### 2. Configuration
Copy the environment template and insert your API keys:
```bash
cp .env.example .env
```
Add your keys inside `.env`:
```env
OPENAI_API_KEY=sk-...
HUGGINGFACEHUB_API_TOKEN=hf_...
```

### 3. Run the App
Launch the Streamlit web server:
```bash
streamlit run app.py
```
*Open your browser at `http://localhost:8501` to use the chatbot!*

---

<div align="center">
  <b>Built by <a href="https://karidasd.github.io/">Karydas</a></b><br>
  <i>AI & Data Science Instructor / PhD Candidate</i>
</div>
