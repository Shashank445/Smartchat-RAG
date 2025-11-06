import io
import os
import time
import streamlit as st
from dotenv import load_dotenv
from openai import RateLimitError, AuthenticationError

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate

from utils import pdfs_to_documents, make_session_key_from_hashes

load_dotenv()

st.set_page_config(page_title="SmartChat RAG", page_icon="📄", layout="wide")
st.title("📄 SmartChat — RAG over your PDFs")

with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("OpenAI API Key", type="password", value=os.getenv("OPENAI_API_KEY", ""))
    model_name = st.selectbox("LLM Model", ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-3.5-turbo"], index=0)
    emb_model = st.selectbox("Embedding Model", ["text-embedding-3-small", "text-embedding-3-large"], index=0)
    chunk_size = st.slider("Chunk size", 256, 2000, 900, step=50)
    chunk_overlap = st.slider("Chunk overlap", 0, 400, 120, step=10)
    k = st.slider("Top-K passages", 1, 10, 4, step=1)
    st.markdown("---")
    st.caption("Tip: Larger chunks work better for PDFs with long paragraphs.")

uploaded_files = st.file_uploader("Upload one or more PDFs", type=["pdf"], accept_multiple_files=True)

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
    st.session_state.docs_key = None

def build_vectorstore(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(docs)
    embeddings = OpenAIEmbeddings(api_key=api_key, model=emb_model)
    return FAISS.from_documents(chunks, embeddings)

def get_retriever():
    return st.session_state.vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": k})

prompt_tmpl = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful AI that answers based on the provided context. "
     "Cite sources using (page X) after relevant sentences. If the answer isn't in the context, say you don't know."),
    ("human", "Question: {question}\n\nContext:\n{context}")
])

def format_docs(docs):
    blocks = []
    for d in docs:
        src = d.metadata.get("source", "doc")
        page = d.metadata.get("page", "?")
        blocks.append(f"[{src} | page {page}]\n{d.page_content}")
    return "\n\n---\n\n".join(blocks)

def build_chain():
    retriever = get_retriever()
    llm = ChatOpenAI(model=model_name, api_key=api_key, temperature=0.2)
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt_tmpl
        | llm
    )
    return chain

col_left, col_right = st.columns([2, 1])

with col_left:
    if uploaded_files and api_key:
        docs = pdfs_to_documents([io.BytesIO(f.read()) for f in uploaded_files])
        key = make_session_key_from_hashes(docs)

        if st.session_state.docs_key != key:
            with st.spinner("Indexing your PDFs (chunking + embedding)…"):
                try:
                    st.session_state.vectorstore = build_vectorstore(docs)
                    st.session_state.docs_key = key
                    time.sleep(0.2)
                    st.success("Index ready! Ask questions on the right ➡️")
                except RateLimitError as e:
                    st.error("❌ **OpenAI API Quota Exceeded**\n\n"
                            "You've exceeded your OpenAI API quota. Please:\n"
                            "1. Check your OpenAI account billing at https://platform.openai.com/account/billing\n"
                            "2. Add payment method or increase your quota\n"
                            "3. Wait for your quota to reset\n\n"
                            f"Error details: {str(e)}")
                except AuthenticationError as e:
                    st.error("❌ **Invalid API Key**\n\n"
                            "Your OpenAI API key is invalid or expired. Please:\n"
                            "1. Check your API key in the sidebar\n"
                            "2. Get a new key from https://platform.openai.com/api-keys\n\n"
                            f"Error details: {str(e)}")
                except Exception as e:
                    error_msg = str(e)
                    if "429" in error_msg or "quota" in error_msg.lower():
                        st.error("❌ **OpenAI API Quota Exceeded**\n\n"
                                "You've exceeded your OpenAI API quota. Please:\n"
                                "1. Check your OpenAI account billing at https://platform.openai.com/account/billing\n"
                                "2. Add payment method or increase your quota\n"
                                "3. Wait for your quota to reset\n\n"
                                f"Error details: {error_msg}")
                    elif "401" in error_msg or "invalid" in error_msg.lower() or "authentication" in error_msg.lower():
                        st.error("❌ **Invalid API Key**\n\n"
                                "Your OpenAI API key is invalid or expired. Please:\n"
                                "1. Check your API key in the sidebar\n"
                                "2. Get a new key from https://platform.openai.com/api-keys\n\n"
                                f"Error details: {error_msg}")
                    else:
                        st.error(f"❌ **Error indexing PDFs**\n\n{error_msg}")
    elif uploaded_files and not api_key:
        st.warning("Please enter your OpenAI API key in the sidebar first.")

    st.markdown("### Examples")
    st.markdown("- \"Summarize this document in 5 bullet points.\"")
    st.markdown("- \"What are the key dates mentioned?\"")
    st.markdown("- \"Extract the action items with owners.\"")

with col_right:
    st.subheader("Ask a question")
    user_q = st.text_input("Type your question about the uploaded PDF(s)")

    if st.button("Ask") and user_q:
        if st.session_state.vectorstore is None:
            st.error("Please upload at least one PDF and wait for indexing.")
        elif not api_key:
            st.error("OpenAI API key is required.")
        else:
            try:
                chain = build_chain()
                with st.spinner("Thinking…"):
                    resp = chain.invoke(user_q)
                st.markdown("### Answer")
                st.write(resp.content)
            except RateLimitError as e:
                st.error("❌ **OpenAI API Quota Exceeded**\n\n"
                        "You've exceeded your OpenAI API quota. Please:\n"
                        "1. Check your OpenAI account billing at https://platform.openai.com/account/billing\n"
                        "2. Add payment method or increase your quota\n"
                        "3. Wait for your quota to reset\n\n"
                        f"Error details: {str(e)}")
            except AuthenticationError as e:
                st.error("❌ **Invalid API Key**\n\n"
                        "Your OpenAI API key is invalid or expired. Please:\n"
                        "1. Check your API key in the sidebar\n"
                        "2. Get a new key from https://platform.openai.com/api-keys\n\n"
                        f"Error details: {str(e)}")
            except Exception as e:
                error_msg = str(e)
                if "429" in error_msg or "quota" in error_msg.lower():
                    st.error("❌ **OpenAI API Quota Exceeded**\n\n"
                            "You've exceeded your OpenAI API quota. Please:\n"
                            "1. Check your OpenAI account billing at https://platform.openai.com/account/billing\n"
                            "2. Add payment method or increase your quota\n"
                            "3. Wait for your quota to reset\n\n"
                            f"Error details: {error_msg}")
                elif "401" in error_msg or "invalid" in error_msg.lower() or "authentication" in error_msg.lower():
                    st.error("❌ **Invalid API Key**\n\n"
                            "Your OpenAI API key is invalid or expired. Please:\n"
                            "1. Check your API key in the sidebar\n"
                            "2. Get a new key from https://platform.openai.com/api-keys\n\n"
                            f"Error details: {error_msg}")
                else:
                    st.error(f"❌ **Error getting answer**\n\n{error_msg}")
