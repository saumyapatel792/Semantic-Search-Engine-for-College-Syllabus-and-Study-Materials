"""
utils/searcher.py
Core search engine — wraps FAISS index, SentenceTransformer, and CrossEncoder re-ranker.
Used by the Streamlit app and the evaluation script.
"""

import json
import time
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine

MODEL_NAME = "all-MiniLM-L6-v2"
CE_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@dataclass
class SearchResult:
    rank: int
    score: float
    title: str
    text: str
    url: str
    passage_id: int
    doc_type: str = "Study Material"
    reference: str = ""
    file_path: str = ""


class SemanticSearchEngine:
    """Semantic search using sentence-transformers + FAISS."""

    def __init__(self, index_path: str, metadata_path: str, model_name: str = MODEL_NAME):
        print("Loading semantic search engine...")
        self.model = SentenceTransformer(model_name)
        self.index = faiss.read_index(index_path)

        with open(metadata_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        print(f"  Model: {model_name}")
        print(f"  Index: {self.index.ntotal} passages")

    def search(self, query: str, top_k: int = 5) -> Tuple[List[SearchResult], float]:
        start = time.time()

        query_vec = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True
        ).astype("float32")

        scores, indices = self.index.search(query_vec, top_k)

        elapsed_ms = (time.time() - start) * 1000

        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx == -1 or idx >= len(self.metadata):
                continue
            meta = self.metadata[idx]
            results.append(SearchResult(
                rank=rank,
                score=float(score),
                title=meta["title"],
                text=meta["text"],
                url=meta.get("url", ""),
                passage_id=meta["id"],
                doc_type=meta.get("doc_type", "Study Material"),
                reference=meta.get("reference", ""),
                file_path=meta.get("file_path", "")
            ))

        return results, elapsed_ms

    def add_new_passages(self, new_passages: list):
        if not new_passages:
            return
        new_texts = [p["text"] for p in new_passages]
        new_embs = self.model.encode(
            new_texts,
            normalize_embeddings=True,
            convert_to_numpy=True
        ).astype("float32")
        self.index.add(new_embs)
        self.metadata.extend(new_passages)


class KeywordSearchEngine:
    """Keyword-based baseline using TF-IDF cosine similarity."""

    def __init__(self, metadata_path: str):
        print("Loading keyword search engine (TF-IDF)...")

        with open(metadata_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        self.texts = [m["text"] for m in self.metadata]

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=50_000,
            stop_words="english"
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.texts)
        print(f"  TF-IDF matrix: {self.tfidf_matrix.shape}")

    def search(self, query: str, top_k: int = 5) -> Tuple[List[SearchResult], float]:
        start = time.time()

        query_vec = self.vectorizer.transform([query])
        scores = sklearn_cosine(query_vec, self.tfidf_matrix)[0]

        top_indices = scores.argsort()[::-1][:top_k]
        elapsed_ms = (time.time() - start) * 1000

        results = []
        for rank, idx in enumerate(top_indices, start=1):
            if scores[idx] <= 0:
                # Skip zero-match entries in keyword search
                continue
            meta = self.metadata[idx]
            results.append(SearchResult(
                rank=rank,
                score=float(scores[idx]),
                title=meta["title"],
                text=meta["text"],
                url=meta.get("url", ""),
                passage_id=meta["id"],
                doc_type=meta.get("doc_type", "Study Material"),
                reference=meta.get("reference", ""),
                file_path=meta.get("file_path", "")
            ))

        return results, elapsed_ms

    def add_new_passages(self, new_passages: list):
        if not new_passages:
            return
        new_texts = [p["text"] for p in new_passages]
        self.texts.extend(new_texts)
        self.metadata.extend(new_passages)
        self.tfidf_matrix = self.vectorizer.fit_transform(self.texts)


class HybridSearchEngine:
    """Advanced Hybrid Search combining TF-IDF + FAISS with Reciprocal Rank Fusion (RRF) and Cross-Encoder Re-ranking."""

    def __init__(self, index_path: str, metadata_path: str, model_name: str = MODEL_NAME, ce_model_name: str = CE_MODEL_NAME):
        print("Loading Hybrid & Re-ranking Search Engine...")

        # Load SentenceTransformer
        self.model = SentenceTransformer(model_name)
        # Load FAISS index
        self.index = faiss.read_index(index_path)

        # Load metadata
        with open(metadata_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        self.texts = [m["text"] for m in self.metadata]

        # Fit TF-IDF Vectorizer
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=50_000,
            stop_words="english"
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.texts)

        # Load Cross-Encoder Re-ranker
        from sentence_transformers import CrossEncoder
        print(f"Loading Cross-Encoder model: {ce_model_name}...")
        self.ce_model = CrossEncoder(ce_model_name, device="cpu")
        print("  Hybrid Search Engine loaded successfully.")

    def search(self, query: str, top_k: int = 5, k_rrf: int = 60) -> Tuple[List[SearchResult], float]:
        start = time.time()

        # 1. Sparse Search
        query_tfidf = self.vectorizer.transform([query])
        sparse_scores = sklearn_cosine(query_tfidf, self.tfidf_matrix)[0]
        # Get top 30 lexical matches
        sparse_indices = sparse_scores.argsort()[::-1][:30]

        # 2. Dense Search
        query_vec = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True
        ).astype("float32")
        dense_scores, dense_indices = self.index.search(query_vec, 30)

        # 3. Reciprocal Rank Fusion (RRF)
        rrf_scores = {}
        
        # Apply RRF for Sparse (Keyword) Search
        for rank, idx in enumerate(sparse_indices, start=1):
            if sparse_scores[idx] <= 0:
                continue
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + (1.0 / (k_rrf + rank))

        # Apply RRF for Dense (Semantic) Search
        for rank, (score, idx) in enumerate(zip(dense_scores[0], dense_indices[0]), start=1):
            if idx == -1 or idx >= len(self.metadata):
                continue
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + (1.0 / (k_rrf + rank))

        if not rrf_scores:
            return [], (time.time() - start) * 1000

        # Sort candidate indices by RRF score descending
        sorted_candidates = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
        # Take the top 15 candidates for expensive Cross-Encoder neural re-ranking
        candidates_indices = sorted_candidates[:15]

        # 4. Neural Cross-Encoder Re-ranking
        candidates = [self.metadata[idx] for idx in candidates_indices]
        pairs = [(query, c["text"]) for c in candidates]
        
        # Predict relevance scores (logits)
        ce_scores = self.ce_model.predict(pairs)

        # Map scores to indices and sort
        ranked_candidates = []
        for idx, ce_score in zip(candidates_indices, ce_scores):
            ranked_candidates.append((idx, float(ce_score)))
        
        ranked_candidates.sort(key=lambda x: x[1], reverse=True)

        # Build search results
        results = []
        for rank, (idx, ce_score) in enumerate(ranked_candidates[:top_k], start=1):
            meta = self.metadata[idx]
            # Convert raw logit scores into a similarity confidence in [0, 1] using Sigmoid
            confidence = 1.0 / (1.0 + np.exp(-ce_score))
            
            results.append(SearchResult(
                rank=rank,
                score=confidence,
                title=meta["title"],
                text=meta["text"],
                url=meta.get("url", ""),
                passage_id=meta["id"],
                doc_type=meta.get("doc_type", "Study Material"),
                reference=meta.get("reference", ""),
                file_path=meta.get("file_path", "")
            ))

        elapsed_ms = (time.time() - start) * 1000
        return results, elapsed_ms

    def add_new_passages(self, new_passages: list):
        if not new_passages:
            return
        new_texts = [p["text"] for p in new_passages]
        self.texts.extend(new_texts)
        self.metadata.extend(new_passages)
        
        # Update FAISS
        new_embs = self.model.encode(
            new_texts,
            normalize_embeddings=True,
            convert_to_numpy=True
        ).astype("float32")
        self.index.add(new_embs)
        
        # Update TF-IDF
        self.tfidf_matrix = self.vectorizer.fit_transform(self.texts)

    def get_surrounding_context(self, passage_id: int, window_size: int = 2) -> list:
        """
        Retrieves passages surrounding the target passage_id that belong to the same document.
        """
        if passage_id < 0 or passage_id >= len(self.metadata):
            return []
            
        target_title = self.metadata[passage_id]["title"]
        context_passages = []
        
        start_idx = max(0, passage_id - window_size)
        end_idx = min(len(self.metadata) - 1, passage_id + window_size)
        
        for idx in range(start_idx, end_idx + 1):
            meta = self.metadata[idx]
            if meta["title"] == target_title:
                context_passages.append({
                    "id": meta["id"],
                    "reference": meta.get("reference", ""),
                    "text": meta["text"],
                    "is_target": (idx == passage_id)
                })
        return context_passages
