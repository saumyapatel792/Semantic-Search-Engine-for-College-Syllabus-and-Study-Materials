"""
Step 3: Build FAISS Vector Index
Loads embeddings and builds a searchable FAISS index.
Run: python build_index.py
"""

import numpy as np
import faiss
import json
import time
from pathlib import Path


def load_embeddings(emb_dir: Path):
    emb_path = emb_dir / "embeddings.npy"
    meta_path = emb_dir / "metadata.json"

    if not emb_path.exists():
        raise FileNotFoundError("embeddings.npy not found. Run embed.py first.")

    embeddings = np.load(emb_path).astype("float32")
    with open(meta_path) as f:
        metadata = json.load(f)

    print(f"Loaded embeddings: {embeddings.shape}")
    return embeddings, metadata


def build_flat_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """
    IndexFlatIP — exact inner product search (= cosine similarity on L2-normalized vecs).
    Gives perfect accuracy; fine for up to ~100k passages on CPU.
    """
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    print(f"Built flat index with {index.ntotal} vectors (dim={dim})")
    return index


def build_ivf_index(embeddings: np.ndarray, nlist: int = 50) -> faiss.IndexIVFFlat:
    """
    IndexIVFFlat — approximate search; faster for >100k passages.
    Needs training before adding vectors.
    """
    dim = embeddings.shape[1]
    quantizer = faiss.IndexFlatIP(dim)
    index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)

    print(f"Training IVF index with nlist={nlist}...")
    index.train(embeddings)
    index.add(embeddings)
    index.nprobe = 10   # number of cells to search (higher = more accurate, slower)
    print(f"Built IVF index with {index.ntotal} vectors (nlist={nlist}, nprobe=10)")
    return index


def benchmark_search(index, embeddings: np.ndarray, k: int = 5, n_queries: int = 20):
    """Quick benchmark: average query time."""
    sample = embeddings[:n_queries]
    start = time.time()
    index.search(sample, k)
    avg_ms = (time.time() - start) / n_queries * 1000
    print(f"Avg query time: {avg_ms:.1f} ms  (k={k}, {n_queries} queries)")


def main():
    emb_dir = Path("embeddings")
    index_dir = Path("models")
    index_dir.mkdir(exist_ok=True)

    embeddings, metadata = load_embeddings(emb_dir)

    # Choose index type based on corpus size
    n = len(embeddings)
    if n < 50_000:
        print(f"\n{n} passages - using exact FlatIP index")
        index = build_flat_index(embeddings)
        index_path = index_dir / "faiss_flat.index"
    else:
        print(f"\n{n} passages - using approximate IVF index")
        index = build_ivf_index(embeddings)
        index_path = index_dir / "faiss_ivf.index"

    print("\nRunning benchmark...")
    benchmark_search(index, embeddings)

    faiss.write_index(index, str(index_path))
    print(f"\nIndex saved -> {index_path}")
    print("Run  streamlit run app.py  to launch the search UI!")


if __name__ == "__main__":
    main()
