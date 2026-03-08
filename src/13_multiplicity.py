import pandas as pd
from statsmodels.stats.multitest import multipletests

df = pd.read_csv("data/stats_temp_pairs.csv")

# metricごとに温度ペア比較が複数ある場合を想定して、metric単位で補正
out = []
for metric, sub in df.groupby("metric"):
    pvals = sub["p_perm"].values
    # Holm-Bonferroni
    rej, p_holm, _, _ = multipletests(pvals, alpha=0.05, method="holm")
    sub2 = sub.copy()
    sub2["p_holm"] = p_holm
    sub2["reject_holm_0.05"] = rej
    out.append(sub2)

df_out = pd.concat(out, ignore_index=True)
df_out.to_csv("data/stats_temp_pairs_corrected.csv", index=False)
print("Wrote: data/stats_temp_pairs_corrected.csv")
print(df_out[["metric","temp_a","temp_b","p_perm","p_holm","reject_holm_0.05"]])