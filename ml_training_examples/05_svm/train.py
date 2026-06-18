from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


df = pd.read_csv(Path(__file__).with_name("data.csv"))
X = df.drop(columns=["label"])
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=5, stratify=y
)

model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=2.0, gamma="scale"))
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("Support Vector Machine")
print(f"accuracy: {accuracy_score(y_test, pred):.3f}")
print("predictions:", list(pred))

