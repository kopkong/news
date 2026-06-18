from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


df = pd.read_csv(Path(__file__).with_name("data.csv"))
X = df.drop(columns=["position"])
y = df["position"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=9, stratify=y
)

model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3))
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("K Nearest Neighbors")
print(f"accuracy: {accuracy_score(y_test, pred):.3f}")
print("test predictions:", list(pred))

