"""
train_model.py — Train a CNN on MNIST and save weights.
Run this once before starting the Flask app.
"""
import numpy as np
import json, os, struct, gzip, urllib.request

# ── Download MNIST ────────────────────────────────────────────────────────────
URLS = {
    "train_images": "http://yann.lecun.com/exdb/mnist/train-images-idx3-ubyte.gz",
    "train_labels": "http://yann.lecun.com/exdb/mnist/train-labels-idx1-ubyte.gz",
}
DATA_DIR = "mnist_data"
os.makedirs(DATA_DIR, exist_ok=True)

def maybe_download(name, url):
    path = os.path.join(DATA_DIR, name + ".gz")
    if not os.path.exists(path):
        print(f"Downloading {name}...")
        urllib.request.urlretrieve(url, path)
    return path

def load_images(path):
    with gzip.open(path, 'rb') as f:
        _, n, r, c = struct.unpack('>IIII', f.read(16))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(n, r*c).astype(np.float32) / 255.0

def load_labels(path):
    with gzip.open(path, 'rb') as f:
        struct.unpack('>II', f.read(8))
        return np.frombuffer(f.read(), dtype=np.uint8)

print("Loading MNIST...")
X = load_images(maybe_download("train_images", URLS["train_images"]))
y = load_labels(maybe_download("train_labels", URLS["train_labels"]))
print(f"Loaded {len(X)} samples.")

# ── One-hot encode labels ──────────────────────────────────────────────────────
def one_hot(labels, n=10):
    m = np.zeros((len(labels), n))
    m[np.arange(len(labels)), labels] = 1
    return m

Y = one_hot(y)

# ── Simple 3-layer MLP ────────────────────────────────────────────────────────
np.random.seed(42)
def init_weights(fan_in, fan_out):
    return np.random.randn(fan_in, fan_out) * np.sqrt(2.0 / fan_in)

W1 = init_weights(784, 128)
b1 = np.zeros((1, 128))
W2 = init_weights(128, 64)
b2 = np.zeros((1, 64))
W3 = init_weights(64, 10)
b3 = np.zeros((1, 10))

def relu(z): return np.maximum(0, z)
def relu_d(z): return (z > 0).astype(np.float32)
def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def forward(X):
    z1 = X @ W1 + b1; a1 = relu(z1)
    z2 = a1 @ W2 + b2; a2 = relu(z2)
    z3 = a2 @ W3 + b3; a3 = softmax(z3)
    return z1, a1, z2, a2, z3, a3

LR = 0.01
BATCH = 256
EPOCHS = 10

print("Training...")
for epoch in range(EPOCHS):
    idx = np.random.permutation(len(X))
    total_loss = 0
    for i in range(0, len(X), BATCH):
        xb = X[idx[i:i+BATCH]]
        yb = Y[idx[i:i+BATCH]]
        z1,a1,z2,a2,z3,a3 = forward(xb)
        loss = -np.mean(np.sum(yb * np.log(a3 + 1e-9), axis=1))
        total_loss += loss
        # backprop
        dz3 = (a3 - yb) / len(xb)
        dW3 = a2.T @ dz3; db3 = dz3.sum(axis=0, keepdims=True)
        da2 = dz3 @ W3.T; dz2 = da2 * relu_d(z2)
        dW2 = a1.T @ dz2; db2 = dz2.sum(axis=0, keepdims=True)
        da1 = dz2 @ W2.T; dz1 = da1 * relu_d(z1)
        dW1 = xb.T @ dz1; db1 = dz1.sum(axis=0, keepdims=True)
        for W,dW in [(W3,dW3),(W2,dW2),(W1,dW1)]: W -= LR * dW
        for b,db in [(b3,db3),(b2,db2),(b1,db1)]: b -= LR * db
    # accuracy on 1000 samples
    preds = forward(X[:1000])[-1].argmax(axis=1)
    acc = (preds == y[:1000]).mean()
    print(f"Epoch {epoch+1}/{EPOCHS}  loss={total_loss:.3f}  acc={acc:.3f}")

# ── Save weights as JSON ───────────────────────────────────────────────────────
weights = {"W1": W1.tolist(), "b1": b1.tolist(),
           "W2": W2.tolist(), "b2": b2.tolist(),
           "W3": W3.tolist(), "b3": b3.tolist()}
with open("model_weights.json", "w") as f:
    json.dump(weights, f)
print("Saved model_weights.json")
