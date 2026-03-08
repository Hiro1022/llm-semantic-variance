from __future__ import annotations
import numpy as np
import pandas as pd

IN_CSV = "data/scores_per_prompt.csv"
B_PERM = 10000
B_BOOT = 10000
ALPHA = 0.05

def signflip_permutation_pvalue(D: np.ndarray, B: int = 10000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    T_obs = float(np.mean(D))
    # sign flip
    eps = rng.choice([-1.0, 1.0], size=(B, D.size))
    T = np.mean(eps * D[None, :], axis=1)
    p = (1.0 + np.sum(np.abs(T) >= abs(T_obs))) / (1.0 + B)
    return float(p)

def bootstrap_ci_mean(D: np.ndarray, B: int = 10000, seed: int = 0, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    P = D.size
    idx = rng.integers(0, P, size=(B, P))
    means = np.mean(D[idx], axis=1)
    lo = np.quantile(means, alpha/2)
    hi = np.quantile(means, 1 - alpha/2)
    return float(lo), float(hi)

def main():
    df = pd.read_csv(IN_CSV)

    # 温度ペア
    pairs = [(0.0, 0.7), (0.7, 1.0), (0.0, 1.0)]

    results = []
    for (vendor, model), g in df.groupby(["model_vendor", "model"], sort=True):
        for metric in ["S_l2", "S_cos"]:
            # pivot: rows=prompt_id, cols=temperature
            piv = g.pivot_table(index=["prompt_id", "category"], columns="temperature", values=metric, aggfunc="mean")
            for (ta, tb) in pairs:
                if ta not in piv.columns or tb not in piv.columns:
                    continue
                D = (piv[ta] - piv[tb]).dropna().to_numpy(dtype=np.float64)  # prompt-unit diffs
                if D.size < 5:
                    continue
                delta = float(np.mean(D))
                pval = signflip_permutation_pvalue(D, B=B_PERM, seed=123)
                ci = bootstrap_ci_mean(D, B=B_BOOT, seed=456, alpha=ALPHA)
                results.append({
                    "model_vendor": vendor,
                    "model": model,
                    "metric": metric,
                    "temp_a": ta,
                    "temp_b": tb,
                    "P_prompts": int(D.size),
                    "delta_mean": delta,
                    "ci_lo": ci[0],
                    "ci_hi": ci[1],
                    "p_perm": pval,
                })

    out = pd.DataFrame(results)
    out.to_csv("data/stats_temp_pairs.csv", index=False)

if __name__ == "__main__":
    main()