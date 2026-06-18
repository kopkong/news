from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split


df = pd.read_csv(Path(__file__).with_name("data.csv"))
X = df.drop(columns=["churn"])
y = df["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=11, stratify=y
)

model = RandomForestClassifier(n_estimators=80, random_state=11)
model.fit(X_train, y_train)
pred = model.predict(X_test)
prob = model.predict_proba(X_test)[:, 1]

print("Random Forest")
print(f"accuracy: {accuracy_score(y_test, pred):.3f}")
print(f"roc_auc: {roc_auc_score(y_test, prob):.3f}")
print(
    "feature_importance:",
    dict(zip(X.columns, [float(v) for v in model.feature_importances_.round(3)])),
)
