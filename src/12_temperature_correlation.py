import pandas as pd
from scipy.stats import spearmanr, pearsonr

df = pd.read_csv("data/scores_per_prompt.csv")

temps = df["temperature"]
l2 = df["S_l2"]
cos = df["S_cos"]

pearson_l2 = pearsonr(temps, l2)
pearson_cos = pearsonr(temps, cos)

spearman_l2 = spearmanr(temps, l2)
spearman_cos = spearmanr(temps, cos)

with open("data/temperature_correlation.txt","w") as f:

    f.write("Temperature vs Semantic Variance Correlation\n\n")

    f.write("Pearson L2\n")
    f.write(str(pearson_l2) + "\n\n")

    f.write("Pearson Cosine\n")
    f.write(str(pearson_cos) + "\n\n")

    f.write("Spearman L2\n")
    f.write(str(spearman_l2) + "\n\n")

    f.write("Spearman Cosine\n")
    f.write(str(spearman_cos) + "\n\n")

print("Wrote: data/temperature_correlation.txt")