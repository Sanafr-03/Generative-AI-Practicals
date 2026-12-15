from pathlib import Path
Path("outputs").mkdir(exist_ok=True)
# Practical 2: Building a Simple Neural Network using Python (TensorFlow/Keras)
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import tensorflow as tf
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

tf.random.set_seed(42)
np.random.seed(42)

# 1. Load and prepare the dataset (8x8 handwritten digit images)
X, y = load_digits(return_X_y=True)
X = X / 16.0                      # scale pixel values to [0, 1]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
print(f"Training samples : {X_train.shape[0]}, Features : {X_train.shape[1]}")
print(f"Testing samples : {X_test.shape[0]}\n")

# 2. Build a simple feed-forward ANN with Keras
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(64,)),
    tf.keras.layers.Dense(128, activation="relu", name="hidden_1"),
    tf.keras.layers.Dense(64, activation="relu", name="hidden_2"),
    tf.keras.layers.Dense(10, activation="softmax", name="output")
])
model.summary()

# 3. Compile the model
model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

# 4. Train the model
history = model.fit(X_train, y_train, epochs=10,
                     validation_split=0.1, batch_size=32, verbose=2)

# 5. Evaluate on unseen test data
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Loss     : {loss:.4f}")

print(f"Test Accuracy : {acc*100:.2f}%")

# 6. Sample predictions
pred = np.argmax(model.predict(X_test[:5], verbose=0), axis=1)
print("Predicted labels :", pred.tolist())
print("Actual labels    :", y_test[:5].tolist())

# 7. Plot training history
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.figure(figsize=(7, 4.2))
plt.plot(history.history["accuracy"], "o-", label="Training accuracy")
plt.plot(history.history["val_accuracy"], "s-", label="Validation accuracy")
plt.title("Simple ANN on Digits Dataset - Training History")
plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend(); plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/p2_training_curve.png", dpi=110)
print("\nTraining curve saved.")
