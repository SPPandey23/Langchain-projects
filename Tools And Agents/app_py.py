
from langchain_groq import ChatGroq
from langchain_community.utilities import ArxivAPIWrapper,WikipediaAPIWrapper
from langchain_community.tools import ArxivQueryRun,DuckDuckGoSearchRun, WikipediaQueryRun
from langchain.agents import create_agent
from langchain_community.callbacks.streamlit import StreamlitCallbackHandler
import os
from dotenv import load_dotenv
import streamlit as st
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

arxiv_wrapper=ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=200)
arxiv=ArxivQueryRun(api_wrapper=arxiv_wrapper)

api_wrapper=WikipediaAPIWrapper(top_k_results=1,doc_content_chars_max=200)
wiki=WikipediaQueryRun(api_wrapper=api_wrapper)

from langchain_community.tools import DuckDuckGoSearchRun

search = DuckDuckGoSearchRun()

st.title('Langchain chat with search')

st.sidebar.title('settings')
if 'messages' not in st.session_state:
  st.session_state['messages']=[
      {'role':'assistant','content':"Hii,I'm a creation of Mayank,how can i help you"}
  ]
for msg in st.session_state.messages:
  st.chat_message(msg['role']).write(msg['content'])
if prompt := st.chat_input(placeholder = 'what is machine learning?'):
  st.session_state.messages.append({'role':'user','content':prompt})
  st.chat_message('user').write(prompt)

  llm = ChatGroq(model = 'Qwen/Qwen3-32b',streaming =True)
  tools = [arxiv,wiki,search]
  agent = create_agent(llm,tools)
  with st.chat_message('assistant'):
    callback = StreamlitCallbackHandler(st.container(),expand_new_thoughts=False)
    response = agent.run(st.session_state.messages,callbacks=[callback])
    st.write(response)

