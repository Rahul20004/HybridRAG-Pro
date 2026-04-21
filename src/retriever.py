from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever


class HybridRetriever:
    def __init__(self, docs, k=5):
        self.k = k

        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        # Dense retriever
        self.vector_db = FAISS.from_documents(docs, self.embeddings)
        self.dense = self.vector_db.as_retriever(search_kwargs={"k": k})

        # Sparse retriever
        self.sparse = BM25Retriever.from_documents(docs)
        self.sparse.k = k

    def retrieve(self, query):
        dense_docs = self.dense.invoke(query)
        sparse_docs = self.sparse.invoke(query)

        # 🔥 Weighted merge (Dense priority)
        scored_docs = {}

        for i, doc in enumerate(dense_docs):
            key = doc.page_content
            scored_docs[key] = scored_docs.get(key, 0) + (self.k - i)

        for i, doc in enumerate(sparse_docs):
            key = doc.page_content
            scored_docs[key] = scored_docs.get(key, 0) + (self.k - i) * 0.7  # less weight

        # Sort by score
        sorted_docs = sorted(scored_docs.items(), key=lambda x: x[1], reverse=True)

        # Return top 3 docs ( important)
        final_docs = [doc for doc, _ in sorted_docs[:3]]

        return final_docs