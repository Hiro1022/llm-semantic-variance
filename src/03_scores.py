from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IN_PATH = ROOT / "data" / "embeddings.npz"
OUT_CSV = ROOT / "data" / "scores_per_prompt.csv"

def mean_pairwise_sq_l2(Z: np.ndarray) -> float:
    n = Z.shape[0]
    s1 = np.sum(Z * Z)
    s2 = np.sum(Z, axis=0)
    sum_pairs = n * s1 - float(np.dot(s2, s2))
    return (2.0 / (n * (n - 1))) * sum_pairs

def mean_pairwise_cos_dist(Z: np.ndarray) -> float:
    eps = 1e-12
    norms = np.linalg.norm(Z, axis=1, keepdims=True) + eps
    U = Z / norms

    n = U.shape[0]
    s = np.sum(U, axis=0)
    sum_dot_pairs = (float(np.dot(s, s)) - n) / 2.0
    mean_cos_sim_pairs = (2.0 / (n * (n - 1))) * sum_dot_pairs
    return 1.0 - mean_cos_sim_pairs

def main():
    dat = np.load(IN_PATH, allow_pickle=True)

    emb = dat["emb"]
    model_vendor = dat["model_vendor"]
    model = dat["model"]
    prompt_id = dat["prompt_id"]
    category = dat["category"]
    temperature = dat["temperature"]

    df = pd.DataFrame({
        "model_vendor": model_vendor,
        "model": model,
        "prompt_id": prompt_id,
        "category": category,
        "temperature": temperature,
    })
    df["idx"] = np.arange(len(df))

    rows = []
    for keys, g in df.groupby(
        ["model_vendor", "model", "prompt_id", "category", "temperature"],
        sort=True
    ):
        idx = g["idx"].to_numpy()
        Z = emb[idx]
        n = Z.shape[0]
        if n < 2:
            continue

        rows.append({
            "model_vendor": keys[0],
            "model": keys[1],
            "prompt_id": keys[2],
            "category": keys[3],
            "temperature": float(keys[4]),
            "n": int(n),
            "S_l2": float(mean_pairwise_sq_l2(Z)),
            "S_cos": float(mean_pairwise_cos_dist(Z)),
        })

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)

if __name__ == "__main__":
    main()