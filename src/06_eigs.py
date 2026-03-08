from __future__ import annotations
import numpy as np
import pandas as pd

IN_NPZ = "data/embeddings.npz"
OUT_CSV = "data/eigs_per_prompt.csv"

def max_eigenvalue_cov(Z: np.ndarray) -> float:
    # Z: (n, d)
    # 共分散の最大固有値（主固有値）
    # n=100, d=768想定でも、対称行列の固有値計算は重いので
    # ここでは共分散を明示せず、中心化後のグラム行列で最大固有値を取る（計算安定）
    # cov = (X^T X)/(n-1), X: centered
    X = Z - Z.mean(axis=0, keepdims=True)
    # power iteration の簡易実装（高速・dが大きくてもOK）
    v = np.random.default_rng(0).normal(size=(X.shape[1],)).astype(np.float64)
    v /= (np.linalg.norm(v) + 1e-12)
    for _ in range(30):
        w = X.T @ (X @ v)
        w_norm = np.linalg.norm(w) + 1e-12
        v = w / w_norm
    # Rayleigh quotient
    num = float(v @ (X.T @ (X @ v)))
    lam_max = num / (X.shape[0] - 1)
    return lam_max

def main():
    dat = np.load(IN_NPZ, allow_pickle=True)
    emb = dat["emb"].astype(np.float64)

    df = pd.DataFrame({
        "model_vendor": dat["model_vendor"],
        "model": dat["model"],
        "prompt_id": dat["prompt_id"],
        "category": dat["category"],
        "temperature": dat["temperature"].astype(float),
        "rep": dat["rep"].astype(int),
        "idx": np.arange(len(emb)),
    })

    rows = []
    grp_cols = ["model_vendor", "model", "prompt_id", "category", "temperature"]

    for keys, g in df.groupby(grp_cols, sort=True):
        idx = g["idx"].to_numpy()
        Z = emb[idx]
        n = Z.shape[0]
        if n < 5:
            continue
        lam = max_eigenvalue_cov(Z)
        rows.append({
            "model_vendor": keys[0],
            "model": keys[1],
            "prompt_id": keys[2],
            "category": keys[3],
            "temperature": float(keys[4]),
            "n": int(n),
            "lambda_max_cov": float(lam),
        })

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)
    print(f"Wrote: {OUT_CSV}")

if __name__ == "__main__":
    main()