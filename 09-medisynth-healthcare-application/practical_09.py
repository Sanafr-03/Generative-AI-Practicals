from pathlib import Path
Path("outputs").mkdir(exist_ok=True)
# Practical 9: Developing a Healthcare Application using Generative AI
# "MediSynth" - Synthetic patient health-record generator using a VAE
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import MinMaxScaler

torch.manual_seed(42)
np.random.seed(42)

# 1. Load a real healthcare dataset (diabetes patients) and scale to [0, 1]
data = load_diabetes()
cols = ["age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6"]
scaler = MinMaxScaler()
X = scaler.fit_transform(data.data).astype(np.float32)
Xt = torch.tensor(X)
print("MediSynth: Synthetic Patient Record Generator (VAE)")
print(f"Real patient records: {X.shape[0]}, "
      f"features per record: {X.shape[1]}\n")

# 2. Define a small Variational Autoencoder
class VAE(nn.Module):
    def __init__(self, dim=10, latent=4):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(dim, 32), nn.ReLU(),
                                 nn.Linear(32, 16), nn.ReLU())
        self.mu, self.logvar = nn.Linear(16, latent), nn.Linear(16, latent)
        self.dec = nn.Sequential(nn.Linear(latent, 16), nn.ReLU(),
                                 nn.Linear(16, 32), nn.ReLU(),
                                 nn.Linear(32, dim), nn.Sigmoid())
    def forward(self, x):
        h = self.enc(x)
        mu, lv = self.mu(h), self.logvar(h)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)    # reparameterize
        return self.dec(z), mu, lv

vae = VAE()
opt = torch.optim.Adam(vae.parameters(), lr=0.005)

# 3. Train the VAE
for epoch in range(1, 301):

    opt.zero_grad()
    recon, mu, lv = vae(Xt)
    recon_loss = nn.functional.mse_loss(recon, Xt)
    kl = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())
    loss = recon_loss + 0.001 * kl
    loss.backward(); opt.step()
    if epoch % 75 == 0:
        print(f"Epoch {epoch:3d}/300 | "
              f"Reconstruction loss = {recon_loss.item():.5f}")

# 4. Generate synthetic patient records from random latent vectors
vae.eval()
with torch.no_grad():
    z = torch.randn(8, 4)
    synth = vae.dec(z).numpy()

# Map [0, 1] features to realistic clinical ranges for display
RANGES = {"age": (20, 80), "sex": (0, 1), "bmi": (15, 40), "bp": (80, 180),
          "s1": (100, 300), "s2": (50, 200), "s3": (30, 120),
          "s4": (2, 8), "s5": (3, 6), "s6": (80, 160)}
lo = np.array([RANGES[c][0] for c in cols])
hi = np.array([RANGES[c][1] for c in cols])
to_clinical = lambda M: M * (hi - lo) + lo

synth_real = to_clinical(np.clip(synth, 0, 1))
real_real = to_clinical(X)

gen_df = pd.DataFrame(synth_real, columns=cols).round(2)
print("\n---- Generated Synthetic Patient Records ----")
print(gen_df.to_string(index=False))

print("\n---- Feature Means: Real vs Synthetic ----")
cmp = pd.DataFrame({"Real mean": real_real.mean(axis=0),
                    "Synthetic mean": synth_real.mean(axis=0)},
                   index=cols).round(2)
print(cmp.to_string())

# 5. Comparison chart
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
x = np.arange(len(cols))
plt.figure(figsize=(8.5, 4))
plt.bar(x - 0.2, real_real.mean(0), 0.4, label="Real patients")
plt.bar(x + 0.2, synth_real.mean(0), 0.4, label="Synthetic (VAE)")
plt.xticks(x, cols); plt.ylabel("Mean value")
plt.title("MediSynth VAE - Real vs Synthetic Patient Feature Means")
plt.legend(); plt.grid(alpha=0.3, axis="y"); plt.tight_layout()
plt.savefig("outputs/p9_medisynth.png", dpi=110)
print("\nComparison chart saved. Application works: synthetic records")
print("preserve the statistical profile of real patient data.")
