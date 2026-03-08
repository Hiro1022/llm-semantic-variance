from __future__ import annotations
import pandas as pd

IN_CSV = "data/scores_per_prompt.csv"
OUT_CSV = "data/between_prompt_summary.csv"

def main():
    df = pd.read_csv(IN_CSV)

    # ここでの「within-prompt」は S_{p,t}（既に計算済み）
    # 「between-prompt」は、同一温度での S_{p,t} のプロンプト間ばらつきとして定義
    # 例：Var_p(S_{p,t}) や IQR を出す

    grp_cols = ["model_vendor", "model", "temperature", "category"]

    rows = []
    for keys, g in df.groupby(grp_cols, sort=True):
        for metric in ["S_l2", "S_cos"]:
            s = g[metric].dropna()
            if len(s) < 2:
                continue
            q1 = s.quantile(0.25)
            q3 = s.quantile(0.75)
            rows.append({
                "model_vendor": keys[0],
                "model": keys[1],
                "temperature": float(keys[2]),
                "category": keys[3],
                "metric": metric,
                "P_prompts": int(len(s)),
                "within_prompt_mean": float(s.mean()),
                "within_prompt_median": float(s.median()),
                "between_prompt_var": float(s.var(ddof=1)),
                "between_prompt_std": float(s.std(ddof=1)),
                "between_prompt_iqr": float(q3 - q1),
            })

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)
    print(f"Wrote: {OUT_CSV}")

if __name__ == "__main__":
    main()