import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/scores_per_prompt.csv")

df0 = df[df["temperature"] == 0.0].copy()
df1 = df[df["temperature"] == 1.0].copy()

merged = df0.merge(
    df1,
    on=["model_vendor", "model", "prompt_id", "category"],
    suffixes=("_0", "_1")
)

merged["delta_l2"] = merged["S_l2_1"] - merged["S_l2_0"]

summary = merged.groupby("category")["delta_l2"].apply(lambda x: (x > 0).mean()).reset_index()
summary.columns = ["category", "positive_ratio"]

plt.figure(figsize=(8, 6))
plt.bar(summary["category"], summary["positive_ratio"])

plt.ylim(0, 1)
plt.ylabel("Proportion of prompts with increased variance")
plt.title("Sign Consistency of Temperature Effect")

plt.tight_layout()
plt.savefig("figure_sign_consistency.png", dpi=300)
plt.show()