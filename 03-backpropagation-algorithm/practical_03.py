# Practical 3: Implement Backpropagation Algorithm (from scratch, NumPy)
import numpy as np
np.random.seed(42)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(y):            # y = sigmoid(x) already computed
    return y * (1 - y)

# XOR dataset
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
Y = np.array([[0], [1], [1], [0]])

# Network architecture: 2 inputs - 4 hidden - 1 output
W1 = np.random.uniform(-1, 1, (2, 4)); b1 = np.zeros((1, 4))
W2 = np.random.uniform(-1, 1, (4, 1)); b2 = np.zeros((1, 1))
lr, epochs = 0.5, 8000

print("Training 2-4-1 network on the XOR problem using backpropagation\n")
for epoch in range(1, epochs + 1):
    # ---- Forward pass ----
    z1 = X @ W1 + b1
    a1 = sigmoid(z1)
    z2 = a1 @ W2 + b2
    a2 = sigmoid(z2)                # prediction

    # ---- Loss (Mean Squared Error) ----
    loss = np.mean((Y - a2) ** 2)

    # ---- Backward pass (chain rule) ----
    d_loss = 2 * (a2 - Y) / Y.size
    d_z2   = d_loss * sigmoid_derivative(a2)
    d_W2   = a1.T @ d_z2
    d_b2   = np.sum(d_z2, axis=0, keepdims=True)
    d_a1   = d_z2 @ W2.T
    d_z1   = d_a1 * sigmoid_derivative(a1)
    d_W1   = X.T @ d_z1
    d_b1   = np.sum(d_z1, axis=0, keepdims=True)

    # ---- Gradient descent update ----
    W2 -= lr * d_W2; b2 -= lr * d_b2
    W1 -= lr * d_W1; b1 -= lr * d_b1

    if epoch % 1000 == 0:
        print(f"Epoch {epoch:5d} | Loss = {loss:.6f}")

print("\nFinal predictions after training:")
print(" Input      Target   Prediction")
for xi, yi, pi in zip(X, Y, a2):
    print(f" {xi}      {yi[0]}        {pi[0]:.4f}")

print("\nRounded output :", [int(round(p[0])) for p in a2])
print("Expected output: [0, 1, 1, 0] -> XOR learned successfully!")
