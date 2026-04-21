import streamlit as st
import tempfile

from langchain_community.document_loaders import PyPDFLoader
from src.retriever import HybridRetriever
from src.reranker import rerank
from src.generator import generate
from src.loader import split_docs

st.title("HybridRAG Pro with PDF Upload ")

# 📄 Upload PDF
uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

query = st.text_input("Ask your question")

if uploaded_file is not None:
    # Save temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        temp_path = tmp_file.name

    # Load PDF
    loader = PyPDFLoader(temp_path)
    documents = loader.load()

    # Chunking
    chunks = split_docs(documents)

    # Create retriever
    retriever = HybridRetriever(chunks)

    if st.button("Run"):
        retrieved = retriever.retrieve(query)
        reranked = rerank(query, retrieved)

        answer = generate(query, reranked)

        st.write("### Answer")
        st.write(answer)