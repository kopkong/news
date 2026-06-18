from pathlib import Path

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


df = pd.read_csv(Path(__file__).with_name("data.csv"))

model = make_pipeline(StandardScaler(), PCA(n_components=2))
components = model.fit_transform(df)
pca = model.named_steps["pca"]

print("PCA")
print("explained_variance_ratio:", pca.explained_variance_ratio_.round(3).tolist())
print(pd.DataFrame(components, columns=["pc1", "pc2"]).round(3))

