import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/eigs_per_prompt.csv")

groups = df.groupby("temperature")["lambda_max_cov"].mean().reset_index()

plt.figure(figsize=(8, 6))
plt.plot(groups["temperature"], groups["lambda_max_cov"], marker="o")

plt.xlabel("Temperature")
plt.ylabel("Mean Principal Eigenvalue")
plt.title("Temperature vs Principal Eigenvalue")

plt.tight_layout()
plt.savefig("figure_eigen.png", dpi=300)
plt.show()