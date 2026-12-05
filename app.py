"""Streamlit UI: upload PDFs, index them, and chat with cited answers.

Run:  streamlit run app.py
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import chromadb
import streamlit as st
from dotenv import load_dotenv

from rag.ingest import chunk_pdf, index_chunks
from rag.llm import ChatModel, Embedder
from rag.pipeline import answer

load_dotenv()

st.set_page_config(page_title="DocuChat - Chat with your PDFs", page_icon="📄", layout="wide")


@st.cache_resource
def get_store():
    client = chromadb.PersistentClient(path=os.getenv("CHROMA_DIR", ".chroma"))
    return client.get_or_create_collection("documents", metadata={"hnsw:space": "cosine"})


@st.cache_resource
def get_models():
    return Embedder(), ChatModel()


collection = get_store()
embedder, chat = get_models()

with st.sidebar:
    st.header("📚 Documents")
    files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if files and st.button("Index documents", type="primary"):
        with st.spinner("Reading, chunking and embedding..."):
            total = 0
            for f in files:
                with tempfile.TemporaryDirectory() as tmp:
                    p = Path(tmp) / f.name
                    p.write_bytes(f.getbuffer())
                    total += index_chunks(collection, embedder, chunk_pdf(p))
        st.success(f"Indexed {total} chunks from {len(files)} file(s).")
    st.caption(f"Chunks in index: {collection.count()}")
    k = st.slider("Excerpts per answer", 2, 10, 5)
    if st.button("Clear chat"):
        st.session_state.messages = []

st.title("📄 DocuChat")
st.caption("Ask questions about your PDFs. Every answer cites the page it came from.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if question := st.chat_input("Ask something about your documents..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching your documents..."):
            result = answer(question, collection, embedder, chat, k=k, history=st.session_state.messages[:-1])
        st.markdown(result.text)
        if result.sources:
            with st.expander("Sources"):
                for s in result.sources:
                    st.markdown(f"**[{s.tag}] {s.source}, page {s.page}** (distance {s.distance:.3f})")
                    st.caption(s.text[:400] + ("..." if len(s.text) > 400 else ""))
    st.session_state.messages.append({"role": "assistant", "content": result.text})
