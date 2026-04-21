def precision_at_k(retrieved, relevant, k=5):
    retrieved_k = retrieved[:k]
    relevant_set = set(relevant)
    hits = sum([1 for doc in retrieved_k if doc in relevant_set])
    return hits / k


def recall_at_k(retrieved, relevant, k=5):
    retrieved_k = retrieved[:k]
    relevant_set = set(relevant)
    hits = sum([1 for doc in retrieved_k if doc in relevant_set])
    return hits / len(relevant_set)


def hit_at_k(retrieved, relevant, k=5):
    retrieved_k = retrieved[:k]
    return any(doc in relevant for doc in retrieved_k)


def evaluate_pipeline(test_cases, retriever, k=5):
    """Run all test cases through the retriever and compute metrics."""
    results = []
    for case in test_cases:
        query = case["query"]
        relevant_keywords = case["relevant_docs"]

        retrieved_docs = retriever.retrieve(query)
        retrieved_texts = [doc.page_content for doc in retrieved_docs]

        # keyword-based relevance: a chunk is 'relevant' if it contains any keyword
        relevant_chunks = [
            text for text in retrieved_texts
            if any(kw.lower() in text.lower() for kw in relevant_keywords)
        ]
        retrieved_ids = [t[:60] for t in retrieved_texts]   # short id for display
        relevant_ids  = [t[:60] for t in relevant_chunks]

        p = precision_at_k(retrieved_ids, relevant_ids, k)
        r = recall_at_k(retrieved_ids, relevant_ids, k) if relevant_ids else 0.0
        h = hit_at_k(retrieved_ids, relevant_ids, k)

        results.append({
            "query": query,
            "precision@k": round(p, 4),
            "recall@k":    round(r, 4),
            "hit@k":       h,
            "retrieved":   len(retrieved_docs),
            "relevant":    len(relevant_chunks),
        })
    return results


def print_evaluation_report(results):
    """Pretty-print evaluation results to stdout."""
    print("\n" + "="*60)
    print(f"{'Query':<40} {'P@K':>6} {'R@K':>6} {'Hit@K':>6}")
    print("-"*60)
    for r in results:
        print(f"{r['query'][:40]:<40} {r['precision@k']:>6.3f} {r['recall@k']:>6.3f} {str(r['hit@k']):>6}")
    avg_p = sum(r["precision@k"] for r in results) / len(results)
    avg_r = sum(r["recall@k"]    for r in results) / len(results)
    hits  = sum(1 for r in results if r["hit@k"])
    print("-"*60)
    print(f"{'AVERAGE':<40} {avg_p:>6.3f} {avg_r:>6.3f} {hits}/{len(results):>3}")
    print("="*60 + "\n")