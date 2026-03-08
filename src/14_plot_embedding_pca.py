import os, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 設定：パスはあなたの環境に合わせて適宜調整してください
SCORES_CSV = "data/scores_per_prompt.csv"
EMB_NPZ = "data/embeddings.npz"
TRUNC_JSONL = "data/truncated_generations.jsonl"
OUT_PNG = "figures/figure_pca_scatter.png"

def temp_bin(x):
    """浮動小数点の温度を丸める"""
    return round(float(x), 1)

def load_embeddings(npz_path: str) -> np.ndarray:
    z = np.load(npz_path, allow_pickle=True)

    # まずあなたのNPZの実キーに合わせる
    if "emb" in z:
        arr = z["emb"]
        if isinstance(arr, np.ndarray) and arr.ndim == 2:
            return arr

    # 互換（念のため）
    if "embeddings" in z:
        arr = z["embeddings"]
        if isinstance(arr, np.ndarray) and arr.ndim == 2:
            return arr

    # 最後の保険：2次元配列を探す
    for k in z.files:
        arr = z[k]
        if isinstance(arr, np.ndarray) and arr.ndim == 2:
            return arr

    raise RuntimeError(f"NPZファイル内に有効な2次元埋め込み配列が見つかりません: {z.files}")

def load_meta_from_jsonl(path):
    p_ids, cats, temps = [], [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            p_ids.append(r["prompt_id"])
            cats.append(r["category"])
            temps.append(temp_bin(r["temperature"]))
    return np.array(p_ids), np.array(cats), np.array(temps)

def pick_representative_prompts(scores_csv):
    """分散の増加率が「平均的」なプロンプトを自動で選ぶ"""
    df = pd.read_csv(scores_csv)
    df["t"] = df["temperature"].apply(temp_bin)

    # T=0.0とT=1.0の分散の差(delta)を計算
    d0 = df[df["t"] == 0.0][["prompt_id", "category", "S_l2"]].rename(columns={"S_l2": "S0"})
    d1 = df[df["t"] == 1.0][["prompt_id", "category", "S_l2"]].rename(columns={"S_l2": "S1"})
    m = d0.merge(d1, on=["prompt_id", "category"])
    m["delta"] = m["S1"] - m["S0"]

    reps = {}
    for cat in ["Factual", "OpenEnded"]:
        sub = m[m["category"] == cat].copy()
        med = sub["delta"].median()
        # 中央値に最も近いprompt_idを取得
        best_id = sub.iloc[(sub["delta"] - med).abs().argsort()[:1]]["prompt_id"].values[0]
        reps[cat] = best_id
    return reps

def pca_project(X0, X_all):
    """T=0.0の基底(PCA)を計算し、全データを射影する"""
    mu0 = X0.mean(axis=0, keepdims=True)
    Xc = X0 - mu0
    # SVDによる主成分抽出
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    W = Vt[:2].T  # 上位2軸
    Y = (X_all - mu0) @ W
    return Y

def main():
    os.makedirs("figures", exist_ok=True)
    
    # 1. データのロード
    reps = pick_representative_prompts(SCORES_CSV)
    Z = load_embeddings(EMB_NPZ)
    p_ids, cats, temps = load_meta_from_jsonl(TRUNC_JSONL)

    # 2. プロット作成
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    colors = {0.0: "#1f77b4", 0.7: "#ff7f0e", 1.0: "#d62728"}

    for ax, cat in zip(axes, ["Factual", "OpenEnded"]):
        pid = reps[cat]
        mask = (p_ids == pid)
        Z_p = Z[mask]
        T_p = temps[mask]

        # T=0.0を基準にPCA射影
        Z0 = Z_p[T_p == 0.0]
        Y = pca_project(Z0, Z_p)

        # 各温度をプロット
        for t in [0.0, 0.7, 1.0]:
            t_mask = (T_p == t)
            ax.scatter(Y[t_mask, 0], Y[t_mask, 1], c=colors[t], label=f"T={t}", alpha=0.6, s=15)

        ax.set_title(f"Category: {cat} (Prompt: {pid})")
        ax.set_xlabel("Principal Component 1")
        ax.set_ylabel("Principal Component 2")
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.6)

    plt.suptitle("Semantic Dispersion Visualization (PCA Projected from T=0.0 Baseline)", fontsize=14)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(OUT_PNG, dpi=300)
    print(f"Success: {OUT_PNG} generated.")

if __name__ == "__main__":
    main()