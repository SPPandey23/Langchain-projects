from posthog import api_key
import streamlit as st
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_history_aware_retriever,create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.prompts import MessagesPlaceholder
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

os.environ['HF_TOKEN']=os.getenv('HF_Token')
os.environ['GROQ_API_KEY']=os.getenv('GROQ_API_KEY')
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


st.title("Conversational RAG With PDF uploads and chat history")
st.write('Upload PDF(s) and chat with their content')


llm = ChatGroq(groq_api_key=api_key,model_name='llama-3.1-8b-instant')
    ##chat interface
session_id = st.text_input("Session ID", value="default_session")
    ##statefully manage chat history
if 'store' not in st.session_state:
        st.session_state.score ={}
file_uploaded=st.file_uploader('Choose A PDF file', type='pdf', accept_multiple_files=True)
    #process uploaded pDFs
if file_uploaded:
        documents = []
        for uploaded_file in file_uploaded:
            temppdf = f'./temp.pdf'
            with open(temppdf,'wb')as file:
                file.write(uploaded_file.getvalue())
                file_name = uploaded_file.name
            loader = PyPDFLoader(temppdf)
            docs = loader.load()
            documents.extend(docs)
# split and create embeddings
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=5000, chunk_overlap=500)
        splits = text_splitter.split_documents(documents)
        vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
        retriever = vectorstore.as_retriever()

        contextualized_prompt =(
        ''' You are a helpful assistant that answers questions using the provided document context.

               Use only the information from the documents to answer the user’s question.
               If the answer is clearly stated in the documents, respond clearly and directly.
               If the documents only partly answer the question, explain what is known and what is missing.
               If the answer is not in the documents, say:
               "I couldn’t find this information in the provided documents."

                Do not guess, assume, or use outside knowledge.
                Keep your answers accurate, clear, and easy to understand.
                       '''
            
        )

        system_prompt = ChatPromptTemplate.from_messages(
            [
                ("system",contextualized_prompt),
                MessagesPlaceholder("chat_history"),
                ("user","{input}"),
            ]
        )
        history_aware_retriever = create_history_aware_retriever(llm=llm,
                                                                retriever=retriever,
                                                                prompt=system_prompt)

##answer prompt

        system_prompt = (
            "You are an assistant for question-answering tasks. "
                "Use the following pieces of retrieved context to answer "
                "the question. If you don't know the answer, say that you "
                "don't know. Use three sentences maximum and keep the "
                "answer concise."
                "make sure to answer in a conversational manner with minimum of 60 words"
                "\n\n"
                "{context}"
        )

        response_sys = ChatPromptTemplate.from_messages(
            [
                ('system',system_prompt),
                MessagesPlaceholder('chat_history'),
                ('user','{input}'),
            ]
        )

        qa_chain = create_stuff_documents_chain(llm,response_sys)
        rag_chain = create_retrieval_chain(history_aware_retriever,qa_chain)


        def get_session_history(session:str)->BaseChatMessageHistory:
            if session not in st.session_state.score:
                st.session_state.score[session]=ChatMessageHistory()
            return st.session_state.score[session]

        conversational_rag_chain=RunnableWithMessageHistory(
            rag_chain,
            get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer"
        )

        user_input = st.text_input("Your question:")
        if user_input:
            session_history = get_session_history(session_id)
            response = conversational_rag_chain.invoke(
                {'input': user_input},
                config ={
                    'configurable': {'session_id':session_id}
                }
            )
            #st.write(st.session_state.score)
            st.write('Assistant:',response['answer'])
            #st.write('Chat History:',session_history.messages)
else:
    st.warning("Please enter your Groq API key to proceed.")            