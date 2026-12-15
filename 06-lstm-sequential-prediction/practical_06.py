from pathlib import Path
Path("outputs").mkdir(exist_ok=True)
# Practical 6: LSTM-based Sequential Data Prediction (PyTorch)
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)

# 1. Generate a sine-wave time series and build sliding-window sequences
t = np.linspace(0, 60, 600)
series = np.sin(t).astype(np.float32)

SEQ = 30                        # look-back window
X, Y = [], []
for i in range(len(series) - SEQ):
    X.append(series[i:i + SEQ])
    Y.append(series[i + SEQ])
X = torch.tensor(X).unsqueeze(-1)           # (N, SEQ, 1)
Y = torch.tensor(Y).unsqueeze(-1)           # (N, 1)

split = int(0.8 * len(X))
Xtr, Xte, Ytr, Yte = X[:split], X[split:], Y[:split], Y[split:]
print(f"Sequence length : {SEQ}")
print(f"Train sequences : {len(Xtr)}, Test sequences : {len(Xte)}\n")

# 2. Define the LSTM model
class LSTMPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=50,
                            num_layers=2, batch_first=True)
        self.fc = nn.Linear(50, 1)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

model = LSTMPredictor()
opt = torch.optim.Adam(model.parameters(), lr=0.01)
criterion = nn.MSELoss()

# 3. Train

for epoch in range(1, 201):
    model.train()
    opt.zero_grad()
    loss = criterion(model(Xtr), Ytr)
    loss.backward()
    opt.step()
    if epoch % 40 == 0:
        print(f"Epoch {epoch:3d}/200 | Train MSE = {loss.item():.6f}")

# 4. Evaluate
model.eval()
with torch.no_grad():
    pred = model(Xte).squeeze(-1).numpy()
mse = np.mean((pred - Yte.squeeze(-1).numpy()) ** 2)
print(f"\nTest MSE = {mse:.6f}")
print("First 6 predictions :", [round(float(v), 3) for v in pred[:6]])
print("First 6 actual      :",
      [round(float(v), 3) for v in Yte.squeeze(-1)[:6]])

# 5. Plot actual vs predicted
plt.figure(figsize=(8, 4))
plt.plot(Yte.squeeze(-1).numpy(), label="Actual", lw=1.6)
plt.plot(pred, "--", label="LSTM Prediction", lw=1.6)
plt.title("LSTM-based Sequential Data Prediction (sine wave)")
plt.xlabel("Time step"); plt.ylabel("Value")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig("outputs/p6_lstm_prediction.png", dpi=110)
print("Prediction plot saved.")
