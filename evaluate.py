"""
evaluate.py — Evaluate and compare search engines on college syllabus/material queries
Run: python evaluate.py
"""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from utils.searcher import SemanticSearchEngine, KeywordSearchEngine, HybridSearchEngine

INDEX_PATH = "models/faiss_flat.index"
METADATA_PATH = "embeddings/metadata.json"

# Academic Test Queries targeting our local documents
TEST_QUERIES = [
    {
        "query": "What are the core topics and units covered in Deep Learning?",
        "relevant_topic": "1-4 Deep learnng.pdf"
    },
    {
        "query": "What is the comparison between Biological Neural Networks and Artificial Neural Networks?",
        "relevant_topic": "MSC_BNN vs ANN.pptx"
    },
    {
        "query": "introduction to neural networks and artificial neurons",
        "relevant_topic": "MSC_Neural_Networks_Introduction - Copy.pptx"
    },
    {
        "query": "What is the proposal for the semantic search engine project?",
        "relevant_topic": "Semantic_Search_Engine_Proposal.docx"
    },
    {
        "query": "deep learning lecture content and ppt slides",
        "relevant_topic": "DL_ppt1.pptx"
    },
    {
        "query": "syllabus content and coverage topics of the course",
        "relevant_topic": "MSC_Coverage.pptx"
    }
]


def precision_at_k(results, relevant_topic: str, k: int) -> float:
    """Fraction of top-K results that match the expected relevant topic file."""
    if not results:
        return 0.0
    hits = sum(
        1 for r in results[:k]
        if relevant_topic.lower() in r.title.lower()
    )
    return hits / k


def reciprocal_rank(results, relevant_topic: str) -> float:
    """Mean Reciprocal Rank (MRR) score calculation."""
    for idx, r in enumerate(results, start=1):
        if relevant_topic.lower() in r.title.lower():
            return 1.0 / idx
    return 0.0


def evaluate_engine(engine, engine_name: str, test_queries: list, k: int = 5):
    print(f"\n{'='*60}")
    print(f"  Evaluating: {engine_name}")
    print(f"{'='*60}")

    p_at_k_scores = []
    mrr_scores = []

    for item in test_queries:
        query = item["query"]
        topic = item["relevant_topic"]
        results, _ = engine.search(query, top_k=k)

        p_k = precision_at_k(results, topic, k)
        rr = reciprocal_rank(results, topic)

        p_at_k_scores.append(p_k)
        mrr_scores.append(rr)

        status = "+" if rr > 0 else "-"
        print(f"  {status}  [{p_k:.2f} P@{k} | {rr:.2f} RR]  {query[:50]} -> Expected: {topic}")

    mean_p_at_k = sum(p_at_k_scores) / len(p_at_k_scores)
    mean_rr = sum(mrr_scores) / len(mrr_scores)

    print(f"\n  Mean Precision@{k}: {mean_p_at_k:.4f}")
    print(f"  Mean Reciprocal Rank (MRR): {mean_rr:.4f}")
    print(f"  Queries with at least 1 hit: {sum(1 for r in mrr_scores if r > 0)}/{len(mrr_scores)}")

    return mean_p_at_k, mean_rr


def main():
    print("Loading search engines for evaluation...")
    semantic_engine = SemanticSearchEngine(INDEX_PATH, METADATA_PATH)
    keyword_engine = KeywordSearchEngine(METADATA_PATH)
    hybrid_engine = HybridSearchEngine(INDEX_PATH, METADATA_PATH)

    K = 4
    sem_p, sem_mrr = evaluate_engine(semantic_engine, "Semantic Search (Bi-Encoder)", TEST_QUERIES, k=K)
    kw_p, kw_mrr = evaluate_engine(keyword_engine, "Keyword Search (TF-IDF)", TEST_QUERIES, k=K)
    hy_p, hy_mrr = evaluate_engine(hybrid_engine, "Hybrid & Re-ranked (RRF + Cross-Encoder)", TEST_QUERIES, k=K)

    print(f"\n{'='*70}")
    print(f"  FINAL COMPARISON  (k={K})")
    print(f"{'='*70}")
    print(f"  {'Metric':<25} {'Semantic':>10} {'Keyword':>10} {'Hybrid+ReRank':>15} {'Winner':>10}")
    print(f"  {'-'*69}")

    def get_winner(s, k_val, h):
        scores = {"Semantic": s, "Keyword": k_val, "Hybrid+ReRank": h}
        return max(scores, key=scores.get)

    print(f"  {'Mean Precision@'+str(K):<25} {sem_p:>10.4f} {kw_p:>10.4f} {hy_p:>15.4f} {get_winner(sem_p, kw_p, hy_p):>10}")
    print(f"  {'MRR':<25} {sem_mrr:>10.4f} {kw_mrr:>10.4f} {hy_mrr:>15.4f} {get_winner(sem_mrr, kw_mrr, hy_mrr):>10}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
