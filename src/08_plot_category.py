import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/scores_per_prompt.csv")

groups = df.groupby(["category", "temperature"])["S_l2"].mean().reset_index()

cats = groups["category"].unique()

plt.figure(figsize=(8, 6))

for c in cats:
    sub = groups[groups["category"] == c]
    plt.plot(sub["temperature"], sub["S_l2"], marker="o", label=c)

plt.xlabel("Temperature")
plt.ylabel("Mean Semantic Variance (S_l2)")
plt.title("Semantic Variance by Prompt Category")
plt.legend()

plt.tight_layout()
plt.savefig("figure_category.png", dpi=300)
plt.show()