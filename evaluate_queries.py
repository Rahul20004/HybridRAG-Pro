"""
evaluate_queries.py — Standalone CLI Evaluation Script
Run this script directly to benchmark the pipeline on predefined test queries.

Usage:
    python evaluate_queries.py --pdf_folder data/papers --k 5
"""

import argparse
import sys
import os

# Ensure src is importable when run from project root
sys.path.insert(0, os.path.dirname(__file__))

from src.loader     import load_pdfs, split_docs
from src.retriever  import HybridRetriever
from src.evaluation import evaluate_pipeline, print_evaluation_report


# ── Default test suite ────────────────────────────────────────────────────────
DEFAULT_TEST_CASES = [
    {
        "query": "What is the attention mechanism?",
        "relevant_docs": ["attention", "query", "key", "value", "softmax"],
    },
    {
        "query": "Explain BERT pre-training objectives",
        "relevant_docs": ["BERT", "masked language model", "next sentence prediction"],
    },
    {
        "query": "What is retrieval augmented generation?",
        "relevant_docs": ["retrieval", "augmented generation", "non-parametric"],
    },
    {
        "query": "How does the transformer encoder work?",
        "relevant_docs": ["encoder", "multi-head attention", "feed-forward", "layer normalization"],
    },
    {
        "query": "What is positional encoding?",
        "relevant_docs": ["positional encoding", "sine", "cosine", "position"],
    },
]


def main():
    parser = argparse.ArgumentParser(description="HybridRAG Pro — CLI Evaluation")
    parser.add_argument("--pdf_folder",    default="data/papers", help="Path to PDF folder")
    parser.add_argument("--chunk_size",    type=int, default=500,  help="Characters per chunk")
    parser.add_argument("--chunk_overlap", type=int, default=100,  help="Chunk overlap")
    parser.add_argument("--k",             type=int, default=5,    help="Top-K for metrics")
    args = parser.parse_args()

    print("\n HybridRAG Pro — Pipeline Evaluation")
    print("="*55)

    print("\n Step 1: Loading PDFs…")
    docs   = load_pdfs(args.pdf_folder)
    chunks = split_docs(docs, args.chunk_size, args.chunk_overlap)

    print("\n🔧 Step 2: Building HybridRetriever…")
    retriever = HybridRetriever(chunks, k=args.k)

    print("\n📊 Step 3: Running Evaluation…")
    results = evaluate_pipeline(DEFAULT_TEST_CASES, retriever, k=args.k)
    print_evaluation_report(results)

    # Optional: save results
    import json
    output_path = "eval_results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"💾 Full results saved to: {output_path}\n")


if __name__ == "__main__":
    main()
