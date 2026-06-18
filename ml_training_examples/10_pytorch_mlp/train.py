from pathlib import Path

import pandas as pd
import torch
from torch import nn


torch.manual_seed(42)

df = pd.read_csv(Path(__file__).with_name("data.csv"))
device = "cuda" if torch.cuda.is_available() else "cpu"

X = torch.tensor(df[["x1", "x2"]].values, dtype=torch.float32, device=device)
y = torch.tensor(df["label"].values.reshape(-1, 1), dtype=torch.float32, device=device)

model = nn.Sequential(
    nn.Linear(2, 8),
    nn.ReLU(),
    nn.Linear(8, 1),
    nn.Sigmoid(),
).to(device)

loss_fn = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

for epoch in range(300):
    pred = model(X)
    loss = loss_fn(pred, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

with torch.no_grad():
    pred_label = (model(X) >= 0.5).float()
    accuracy = (pred_label == y).float().mean().item()

print("PyTorch MLP")
print(f"device: {device}")
print(f"loss: {loss.item():.4f}")
print(f"accuracy: {accuracy:.3f}")

