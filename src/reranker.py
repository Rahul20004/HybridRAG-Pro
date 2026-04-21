import os
import cohere
from dotenv import load_dotenv

load_dotenv()

co = cohere.Client(os.getenv("COHERE_API_KEY"))


def rerank(query, docs, top_n=3):
    """Rerank retrieved documents using Cohere"""

    # Convert docs to text safely
    texts = [
        doc.page_content if hasattr(doc, "page_content") else str(doc)
        for doc in docs
    ]

    try:
        response = co.rerank(
            query=query,
            documents=texts,
            top_n=top_n,
            model="rerank-english-v3.0"  # ✅ stable model
        )

        # get top docs
        reranked_docs = [docs[r.index] for r in response.results]

        return reranked_docs

    except Exception as e:
        print("Rerank Error:", e)
        return docs[:top_n]  # fallback