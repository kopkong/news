from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text


df = pd.read_csv(Path(__file__).with_name("data.csv"))
X = df.drop(columns=["species"])
y = df["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=3, stratify=y
)

model = DecisionTreeClassifier(max_depth=3, random_state=3)
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("Decision Tree")
print(f"accuracy: {accuracy_score(y_test, pred):.3f}")
print(export_text(model, feature_names=list(X.columns)))

