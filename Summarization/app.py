import validators,streamlit as st
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_classic.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import YoutubeLoader,UnstructuredURLLoader
import os
import re
from dotenv import load_dotenv
load_dotenv()

key = os.getenv("GROQ_API_KEY")

st.set_page_config(page_title="LangChain: Summarize Text From YT or Website", page_icon="🦜")
st.title("🦜 LangChain: Summarize Text From YT or Website")
st.subheader('Summarize URL')


generic_url = st.text_input('URL',label_visibility='collapsed')

def remove_think_blocks(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

llm = ChatGroq(model='Qwen/Qwen3-32B',api_key=key)


prompt_template = """
Provide a clear and concise 400-word summary of the following content:

Content:
{text}
"""

prompt = PromptTemplate(
    template=prompt_template,
    input_variables=["text"]
)

if st.button("Summarize the Content from YT or Website"):

    if not generic_url.strip():
        st.error("Please provide a URL to get started")

    elif not validators.url(generic_url):
        st.error("Please enter a valid URL")

    else:
        try:
            with st.spinner("Processing and generating summary..."):

                if "youtube.com" in generic_url or "youtu.be" in generic_url:
                    loader = YoutubeLoader.from_youtube_url(
                        generic_url,
                        add_video_info=False
                    )
                else:
                    loader = UnstructuredURLLoader(
                        urls=[generic_url],
                        ssl_verify=False,
                        headers={
                            "User-Agent": "Mozilla/5.0"
                        }
                    )

                docs = loader.load()

                chain = load_summarize_chain(
                    llm=llm,
                    chain_type="stuff",
                    prompt=prompt
                )

                result = chain.invoke(docs)

                st.success("Summary generated successfully 🚀")
                clean_output = remove_think_blocks(result["output_text"])
                st.write(clean_output)



        except Exception as e:
            st.exception(e)       
                   