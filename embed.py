"""
Step 2: Generate Sentence Embeddings
Encodes all passages into dense vectors using a pre-trained transformer.
Run: python embed.py
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import time

MODEL_NAME = "all-MiniLM-L6-v2"   # 22 MB — fast and CPU-friendly
BATCH_SIZE = 32                     # tune down to 16 if you have <4 GB RAM


def load_passages(data_dir: Path):
    csv_path = data_dir / "passages.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            "passages.csv not found. Please run data_prep.py first."
        )
    df = pd.DataFrame(pd.read_csv(csv_path))
    texts = df["text"].tolist()
    metadata = df.to_dict(orient="records")
    print(f"Loaded {len(texts)} passages from {df['title'].nunique()} articles.")
    return texts, metadata


def generate_embeddings(texts: list, model_name: str = MODEL_NAME) -> np.ndarray:
    print(f"\nLoading model: {model_name}...")
    model = SentenceTransformer(model_name)

    print(f"Encoding {len(texts)} passages in batches of {BATCH_SIZE}...")
    print("(This may take a few minutes on CPU — grab a coffee!)\n")

    start = time.time()
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,    # L2 normalize for cosine similarity
        convert_to_numpy=True
    )
    elapsed = time.time() - start

    print(f"\nEncoding complete in {elapsed:.1f}s")
    print(f"Embedding shape: {embeddings.shape}  "
          f"({embeddings.shape[0]} passages x {embeddings.shape[1]} dims)")
    return embeddings


def save_artifacts(embeddings: np.ndarray, metadata: list, output_dir: Path):
    output_dir.mkdir(exist_ok=True)

    np.save(output_dir / "embeddings.npy", embeddings)
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved embeddings  -> embeddings/embeddings.npy")
    print(f"Saved metadata    -> embeddings/metadata.json")
    size_mb = (output_dir / "embeddings.npy").stat().st_size / (1024 ** 2)
    print(f"Embeddings file size: {size_mb:.1f} MB")


def main():
    data_dir = Path("data")
    output_dir = Path("embeddings")

    texts, metadata = load_passages(data_dir)
    embeddings = generate_embeddings(texts)
    save_artifacts(embeddings, metadata, output_dir)

    print("\nAll done! Run  python build_index.py  next.")


if __name__ == "__main__":
    main()
