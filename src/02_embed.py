from __future__ import annotations
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
from utils import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
IN_PATH = ROOT / "data" / "truncated_generations.jsonl"
OUT_PATH = ROOT / "data" / "embeddings.npz"

MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
BATCH_SIZE = 32

def main():
    rows = read_jsonl(IN_PATH)
    if len(rows) == 0:
        raise RuntimeError(f"No rows found in {IN_PATH}")

    texts = [r["text_trunc"] for r in rows]
    model = SentenceTransformer(MODEL_NAME)

    emb = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    meta = {
        "model_vendor": np.array([r["model_vendor"] for r in rows], dtype=object),
        "model": np.array([r["model"] for r in rows], dtype=object),
        "prompt_id": np.array([r["prompt_id"] for r in rows], dtype=object),
        "category": np.array([r["category"] for r in rows], dtype=object),
        "temperature": np.array([r["temperature"] for r in rows], dtype=np.float32),
        "rep": np.array([r["rep"] for r in rows], dtype=np.int32),
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_PATH, emb=emb, **meta)

if __name__ == "__main__":
    main()