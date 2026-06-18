from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


DATA_PATH = Path(__file__).with_name("data.csv")


df = pd.read_csv(DATA_PATH)
X = df[["size_m2", "bedrooms", "age_years"]]
y = df["price_wan"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("Linear Regression")
print(f"MAE: {mean_absolute_error(y_test, pred):.2f} wan")
print(f"R2: {r2_score(y_test, pred):.3f}")
print("coefficients:", dict(zip(X.columns, [float(v) for v in model.coef_.round(3)])))
print("intercept:", round(model.intercept_, 3))
