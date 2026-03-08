import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/scores_per_prompt.csv")

temps = sorted(df["temperature"].unique())
data = [df[df["temperature"] == t]["S_l2"] for t in temps]

plt.figure(figsize=(8, 6))
plt.boxplot(data, labels=[str(t) for t in temps])

plt.xlabel("Temperature")
plt.ylabel("Semantic variance (S_l2)")
plt.title("Temperature vs Semantic Variance")

plt.tight_layout()
plt.savefig("figure_variance.png", dpi=300)
plt.show()