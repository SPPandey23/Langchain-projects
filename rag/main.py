import streamlit as st
import os
import time
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFDirectoryLoader


load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")


llm = ChatGroq(
    model="Llama3-70b-8192",
    groq_api_key=groq_api_key
)

prompt = ChatPromptTemplate.from_template(
    """
    Answer the question using ONLY the context below.
    Be precise and relevant.

    <context>
    {context}
    </context>

    Question: {input}
    """
)


def vector_embedding():
   if "vectors" not in st.session_state:
        st.session_state.embeddings=OllamaEmbeddings(model="llama3.2")
        st.session_state.loader=PyPDFDirectoryLoader("research paper") ## Data Ingestion step
        st.session_state.docs=st.session_state.loader.load() ## Document Loading
        st.session_state.text_splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
        st.session_state.final_documents=st.session_state.text_splitter.split_documents(st.session_state.docs[:50])
        st.session_state.vectors=FAISS.from_documents(st.session_state.final_documents,st.session_state.embeddings)


st.title("RAG Application with Groq + Llama 3")

user_prompt = st.text_input("Enter your query from the research paper")

if st.button("Document Embedding"):
    vector_embedding()
    st.success("Vector Database is ready ")


if user_prompt:
    if "vectors" not in st.session_state:
    
        retriever = st.session_state.vectors.as_retriever()

        document_chain = create_stuff_documents_chain(llm, prompt)
        retrieval_chain = create_retrieval_chain(
            retriever,
            document_chain
        )

        start = time.process_time()
        response = retrieval_chain.invoke({"input": user_prompt})
        end = time.process_time()

        st.write(f"⏱ Response time: {end - start:.2f}s")
        st.write(response["answer"])

        with st.expander("📄 Document Similarity Search"):
            for i, doc in enumerate(response["context"]):
                st.write(doc.page_content)
                st.write("-" * 50)
##use openai or other embeddings as the ollama will take forever to laod the