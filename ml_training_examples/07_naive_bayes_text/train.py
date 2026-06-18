from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline


df = pd.read_csv(Path(__file__).with_name("texts.csv"))
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.33, random_state=13, stratify=df["label"]
)

model = make_pipeline(CountVectorizer(), MultinomialNB())
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("Naive Bayes Text Classifier")
print(f"accuracy: {accuracy_score(y_test, pred):.3f}")
print(classification_report(y_test, pred, zero_division=0))
print("sample:", model.predict(["payment error on invoice"])[0])

