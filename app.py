from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np, json, base64, re
from PIL import Image
import io, os

app = Flask(__name__, static_folder='static')
CORS(app)

# ── Load weights ──────────────────────────────────────────────────────────────
WEIGHTS_FILE = "model_weights.json"
W1=W2=W3=b1=b2=b3=None

def load_model():
    global W1,W2,W3,b1,b2,b3
    if not os.path.exists(WEIGHTS_FILE):
        return False
    with open(WEIGHTS_FILE) as f:
        w = json.load(f)
    W1=np.array(w["W1"]); b1=np.array(w["b1"])
    W2=np.array(w["W2"]); b2=np.array(w["b2"])
    W3=np.array(w["W3"]); b3=np.array(w["b3"])
    return True

def relu(z): return np.maximum(0, z)
def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def predict(pixel_array):
    x = np.array(pixel_array).reshape(1, 784).astype(np.float32)
    a1 = relu(x @ W1 + b1)
    a2 = relu(a1 @ W2 + b2)
    probs = softmax(a2 @ W3 + b3)[0]
    return probs.tolist()

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/predict', methods=['POST'])
def predict_route():
    if W1 is None:
        return jsonify({"error": "Model not loaded. Run train_model.py first."}), 503
    data = request.get_json()
    img_data = data.get('image', '')
    # Decode base64 PNG from canvas
    img_data = re.sub('^data:image/.+;base64,', '', img_data)
    img_bytes = base64.b64decode(img_data)
    img = Image.open(io.BytesIO(img_bytes)).convert('L')
    img = img.resize((28, 28), Image.LANCZOS)
    pixels = np.array(img).astype(np.float32) / 255.0
    pixels = pixels.flatten().tolist()
    probs = predict(pixels)
    predicted = int(np.argmax(probs))
    confidence = float(max(probs)) * 100
    return jsonify({
        "predicted": predicted,
        "confidence": round(confidence, 1),
        "probabilities": [round(p * 100, 2) for p in probs]
    })

if __name__ == '__main__':
    loaded = load_model()
    if not loaded:
        print("⚠  model_weights.json not found. Run train_model.py first.")
    else:
        print("✓ Model loaded.")
    app.run(debug=True, port=5001)
