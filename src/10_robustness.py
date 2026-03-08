import pandas as pd
import numpy as np

SCORES_PATH = "data/scores_per_prompt.csv"
OUT_PATH = "data/robustness_summary.txt"

def cohens_d_paired(x, y):
    diff = x - y
    return diff.mean() / diff.std(ddof=1)

def sign_consistency(diff):
    pos = (diff > 0).sum()
    neg = (diff < 0).sum()
    zero = (diff == 0).sum()
    total = len(diff)
    return {
        "positive": int(pos),
        "negative": int(neg),
        "zero": int(zero),
        "positive_ratio": float(pos / total),
        "negative_ratio": float(neg / total),
    }

def main():
    df = pd.read_csv(SCORES_PATH)

    # 温度0.0と1.0を比較
    df_00 = df[df["temperature"] == 0.0].copy()
    df_10 = df[df["temperature"] == 1.0].copy()

    merged = df_00.merge(
        df_10,
        on=["model_vendor", "model", "prompt_id", "category"],
        suffixes=("_0", "_1")
    )

    # L2
    diff_l2 = merged["S_l2_1"] - merged["S_l2_0"]
    sign_l2 = sign_consistency(diff_l2)
    d_l2 = cohens_d_paired(merged["S_l2_1"], merged["S_l2_0"])

    # cosine
    diff_cos = merged["S_cos_1"] - merged["S_cos_0"]
    sign_cos = sign_consistency(diff_cos)
    d_cos = cohens_d_paired(merged["S_cos_1"], merged["S_cos_0"])

    # L2とcosineの整合性
    corr_all = merged["S_l2_1"].corr(merged["S_cos_1"])
    corr_diff = diff_l2.corr(diff_cos)

    # カテゴリ別
    cat_rows = []
    for cat in sorted(merged["category"].unique()):
        sub = merged[merged["category"] == cat]
        d_l2_cat = cohens_d_paired(sub["S_l2_1"], sub["S_l2_0"])
        d_cos_cat = cohens_d_paired(sub["S_cos_1"], sub["S_cos_0"])
        sign_l2_cat = sign_consistency(sub["S_l2_1"] - sub["S_l2_0"])
        sign_cos_cat = sign_consistency(sub["S_cos_1"] - sub["S_cos_0"])

        cat_rows.append({
            "category": cat,
            "n_prompts": len(sub),
            "l2_positive_ratio": sign_l2_cat["positive_ratio"],
            "cos_positive_ratio": sign_cos_cat["positive_ratio"],
            "l2_cohens_d": d_l2_cat,
            "cos_cohens_d": d_cos_cat,
        })

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write("=== Robustness Summary ===\n\n")

        f.write("[Overall: Temperature 0.0 -> 1.0]\n")
        f.write(f"L2 sign consistency: {sign_l2['positive']} / {len(diff_l2)} "
                f"({sign_l2['positive_ratio']:.3f})\n")
        f.write(f"Cosine sign consistency: {sign_cos['positive']} / {len(diff_cos)} "
                f"({sign_cos['positive_ratio']:.3f})\n")
        f.write(f"L2 Cohen's d: {d_l2:.4f}\n")
        f.write(f"Cosine Cohen's d: {d_cos:.4f}\n")
        f.write(f"Correlation between S_l2 and S_cos at temp=1.0: {corr_all:.4f}\n")
        f.write(f"Correlation between L2 diff and Cosine diff: {corr_diff:.4f}\n\n")

        f.write("[By Category]\n")
        for row in cat_rows:
            f.write(
                f"{row['category']}: n={row['n_prompts']}, "
                f"L2 sign ratio={row['l2_positive_ratio']:.3f}, "
                f"Cos sign ratio={row['cos_positive_ratio']:.3f}, "
                f"L2 d={row['l2_cohens_d']:.4f}, "
                f"Cos d={row['cos_cohens_d']:.4f}\n"
            )

    print(f"Wrote: {OUT_PATH}")

if __name__ == "__main__":
    main()