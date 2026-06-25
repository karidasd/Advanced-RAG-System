import os
from langchain.chains import ConversationalRetrievalChain
from langchain_openai import ChatOpenAI
from langchain_community.llms import HuggingFaceHub
from langchain.memory import ConversationBufferMemory

def build_rag_chain(vector_store, use_openai=True):
    """
    Builds the Retrieval-Augmented Generation (RAG) conversational chain.
    """
    # Initialize Memory to keep chat context
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True
    )
    
    # Select the LLM
    if use_openai and os.getenv("OPENAI_API_KEY"):
        llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)
    else:
        # Fallback to a free HuggingFace model if no OpenAI key is provided
        # Requires HUGGINGFACEHUB_API_TOKEN
        llm = HuggingFaceHub(
            repo_id="HuggingFaceH4/zephyr-7b-beta",
            model_kwargs={"temperature": 0.1, "max_length": 512}
        )
        
    # Build the Retrieval Chain
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vector_store.as_retriever(search_kwargs={"k": 3}),
        memory=memory
    )
    
    return chain
