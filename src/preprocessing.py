import re
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.schema import Document


# 🔹 Step 1: Load PDF
def load_pdf(file_path):
    loader = PyPDFLoader(file_path)
    return loader.load()


# 🔹 Step 2: Clean text
def clean_text(text):
    # remove multiple spaces
    text = re.sub(r'\s+', ' ', text)

    # remove special characters (optional)
    text = re.sub(r'[^\w\s\.\,\?\-]', '', text)

    # remove repeated words
    text = re.sub(r'\b(\w+)( \1\b)+', r'\1', text)

    # remove very short lines
    text = " ".join([line for line in text.split('.') if len(line) > 20])
    # remove weird patterns like [1][2]
    text = re.sub(r'\[\d+\]', '', text)

    return text.strip()


# 🔹 Step 3: Remove duplicates
def remove_duplicates(docs):
    seen = set()
    unique_docs = []

    for doc in docs:
        content = doc.page_content.strip()
        if content not in seen:
            seen.add(content)
            unique_docs.append(doc)

    return unique_docs


# 🔹 Step 4: Chunking
def split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    return splitter.split_documents(docs)


# 🔹 Step 5: Full pipeline
def preprocess_pdf(file_path):
    raw_docs = load_pdf(file_path)

    cleaned_docs = []
    for doc in raw_docs:
        cleaned_text = clean_text(doc.page_content)
        cleaned_docs.append(Document(page_content=cleaned_text))

    unique_docs = remove_duplicates(cleaned_docs)

    final_chunks = split_documents(unique_docs)

    return final_chunks