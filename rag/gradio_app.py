import gradio as gr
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

# Load environment variables
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

# Initialize LLM
llm = ChatGroq(
    model="Llama3-70b-8192",
    groq_api_key=groq_api_key
)

# Define Prompt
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
    """
    Initializes the vector embeddings and FAISS vector store.
    Returns the vector store object and a status message.
    """
    try:
        if not os.path.exists("research paper"):
            return None, "Error: 'research paper' directory not found."
            
        embeddings = OllamaEmbeddings(model="llama3.2")
        loader = PyPDFDirectoryLoader("research paper")
        docs = loader.load()
        
        if not docs:
            return None, "Error: No documents found in 'research paper' directory."

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        final_documents = text_splitter.split_documents(docs[:50]) # Use first 50 docs as in main.py
        vectors = FAISS.from_documents(final_documents, embeddings)
        return vectors, "Vector Database is ready"
    except Exception as e:
        return None, f"An error occurred: {str(e)}"

def answering_query(query, vectors):
    """
    Processes the user query using the RAG chain.
    Returns the answer, response time, and source documents.
    """
    if not query:
        return "", "", ""
    if vectors is None:
        return "Please click 'Document Embedding' first to initialize the database.", "", ""

    try:
        retriever = vectors.as_retriever()
        document_chain = create_stuff_documents_chain(llm, prompt)
        retrieval_chain = create_retrieval_chain(retriever, document_chain)

        start = time.process_time()
        response = retrieval_chain.invoke({"input": query})
        end = time.process_time()

        answer = response["answer"]
        response_time = f"⏱ Response time: {end - start:.2f}s"
        
        # Format context documents
        context_str = ""
        if "context" in response:
            for i, doc in enumerate(response["context"]):
                context_str += doc.page_content + "\n" + ("-" * 50) + "\n"
        
        return answer, response_time, context_str
    except Exception as e:
        return f"Error processing query: {str(e)}", "", ""

# Build Gradio UI
with gr.Blocks(title="RAG Application with Groq + Llama 3") as demo:
    gr.Markdown("# RAG Application with Groq + Llama 3")
    
    # State to hold the vector store
    vector_store_state = gr.State(None)

    with gr.Row():
        embed_btn = gr.Button("Document Embedding", variant="primary")
        status_output = gr.Textbox(label="Status", interactive=False, placeholder="Click button to load documents...")

    with gr.Column():
        query_input = gr.Textbox(label="Enter your query from the research paper", placeholder="Type your question here...")
        submit_btn = gr.Button("Submit Query")
    
    with gr.Row():
        answer_output = gr.Textbox(label="Answer", interactive=False, lines=5)
        time_output = gr.Textbox(label="Response Time", interactive=False)

    with gr.Accordion("📄 Document Similarity Search", open=False):
        context_output = gr.Textbox(label="Source Documents", interactive=False, lines=10)

    # Event handlers
    embed_btn.click(
        fn=vector_embedding,
        inputs=[],
        outputs=[vector_store_state, status_output]
    )
    
    submit_btn.click(
        fn=answering_query,
        inputs=[query_input, vector_store_state],
        outputs=[answer_output, time_output, context_output]
    )
    
    # Allow submitting by pressing Enter on the query textbox
    query_input.submit(
        fn=answering_query,
        inputs=[query_input, vector_store_state],
        outputs=[answer_output, time_output, context_output]
    )

if __name__ == "__main__":
    demo.launch()
