from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


df = pd.read_csv(Path(__file__).with_name("data.csv"))

model = KMeans(n_clusters=3, n_init=20, random_state=21)
labels = model.fit_predict(df[["x", "y"]])

print("K-Means")
print("centers:")
print(pd.DataFrame(model.cluster_centers_, columns=["x", "y"]).round(3))
print(f"silhouette: {silhouette_score(df[['x', 'y']], labels):.3f}")
print("labels:", [int(label) for label in labels])
