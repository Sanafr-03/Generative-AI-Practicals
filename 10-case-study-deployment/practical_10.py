# Practical 10: Case Study and Deployment - Challenges in Real-world
# Generative AI (deployment demo: save, load, quantize, benchmark a model)
import os
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.manual_seed(42)

# 1. Train a small generative-AI style classifier to deploy
X, y = load_digits(return_X_y=True)
X = (X / 16.0).astype(np.float32)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

net = nn.Sequential(nn.Linear(64, 128), nn.ReLU(),
                    nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))
opt = torch.optim.Adam(net.parameters(), lr=0.001)
Xtr_t, ytr_t = torch.tensor(Xtr), torch.tensor(ytr)
for epoch in range(150):
    opt.zero_grad()
    loss = nn.functional.cross_entropy(net(Xtr_t), ytr_t)
    loss.backward(); opt.step()
acc = (net(torch.tensor(Xte)).argmax(1) == torch.tensor(yte)).float().mean()
print(f"Model trained. Test accuracy = {acc*100:.2f}%\n")

# 2. Save and reload the model (deployment packaging)
torch.save(net.state_dict(), "genai_model.pt")
size_fp32 = os.path.getsize("genai_model.pt") / 1024
deployed = nn.Sequential(nn.Linear(64, 128), nn.ReLU(),
                         nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))
deployed.load_state_dict(torch.load("genai_model.pt", weights_only=True))
deployed.eval()
print(f"Model saved to genai_model.pt ({size_fp32:.1f} KB) and reloaded.")

# 3. Optimize for deployment: dynamic quantization (compresses weights)
qnet = torch.quantization.quantize_dynamic(net, {nn.Linear}, dtype=torch.qint8)
torch.save(qnet.state_dict(), "genai_model_int8.pt")
size_int8 = os.path.getsize("genai_model_int8.pt") / 1024

print(f"Quantized INT8 model size = {size_int8:.1f} KB "
      f"({size_fp32/size_int8:.1f}x smaller)")

# 4. Benchmark inference latency (real-world serving metric)
def bench(m, n=300):
    x = torch.tensor(Xte[:1])
    with torch.no_grad():
        t0 = time.perf_counter()
        for _ in range(n):
            m(x)
        return (time.perf_counter() - t0) / n * 1000

print(f"Avg latency FP32 : {bench(deployed):.3f} ms/sample")
print(f"Avg latency INT8 : {bench(qnet):.3f} ms/sample")

# 5. Simulate a deployed prediction service
def predict_service(patient_sample):
    with torch.no_grad():
        probs = torch.softmax(qnet(torch.tensor(patient_sample)), dim=1)
    cls = int(probs.argmax())
    return {"prediction": cls, "confidence": round(float(probs.max()), 4)}

print("\nDeployed service response for 3 live requests:")
for i in range(3):
    print(f" Request #{i+1} -> {predict_service(Xte[i:i+1])}")
os.remove("genai_model.pt"); os.remove("genai_model_int8.pt")
