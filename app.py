from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
import cv2
import os
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ==========================================================
# 🔹 Custom Layers (HARUS SAMA DENGAN TRAINING)
# ==========================================================
@tf.keras.utils.register_keras_serializable()
class L2Normalize(tf.keras.layers.Layer):
    def call(self, x):
        return tf.math.l2_normalize(x, axis=1)

# ==========================================================
# 🔹 CONFIG
# ==========================================================
IMG_H, IMG_W = 155, 220
EMBED_PATH = "embedding_model_clean.keras"
METRIC_PATH = "metrics.npz"

# ==========================================================
# 🔹 Load Model
# ==========================================================
print("🔹 Loading embedding model...")
embedding_model = tf.keras.models.load_model(
    EMBED_PATH,
    compile=False
)
print("✅ Model loaded")

# ==========================================================
# 🔹 Load Threshold
# ==========================================================
if os.path.exists(METRIC_PATH):
    data = np.load(METRIC_PATH)
    eer_threshold = float(data["eer_threshold"])
else:
    eer_threshold = -0.55

# 🔥 STRICT threshold (WAJIB)
STRICT_THRESHOLD = eer_threshold - 0.15

print("🔹 EER threshold      :", eer_threshold)
print("🔥 STRICT threshold   :", STRICT_THRESHOLD)

# ==========================================================
# 🔹 Flask Init
# ==========================================================
app = Flask(__name__)

# ==========================================================
# 🔹 PREPROCESS (IDENTIK TRAINING)
# ==========================================================
def preprocess_signature_file(file):
    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Cannot decode image")

    # Handle channels
    if len(img.shape) == 2:
        gray = img
    elif img.shape[2] == 4:
        rgb = img[:, :, :3].astype(np.float32)
        alpha = img[:, :, 3].astype(np.float32) / 255.0
        white = np.ones_like(rgb) * 255
        blended = rgb * alpha[..., None] + white * (1 - alpha[..., None])
        gray = cv2.cvtColor(blended.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    _, bw = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        raise ValueError("No signature contour found")

    x, y, w, h = cv2.boundingRect(max(cnts, key=cv2.contourArea))
    sig = bw[y:y+h, x:x+w]

    scale = min((IMG_H - 10) / h, (IMG_W - 10) / w)
    new_h, new_w = int(h * scale), int(w * scale)
    sig = cv2.resize(sig, (new_w, new_h))

    canvas = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    top = (IMG_H - new_h) // 2
    left = (IMG_W - new_w) // 2
    canvas[top:top+new_h, left:left+new_w] = sig

    canvas = canvas.astype("float32") / 255.0
    canvas = np.stack([canvas]*3, axis=-1)
    canvas = preprocess_input(canvas * 255.0)

    return np.expand_dims(canvas, axis=0)

# ==========================================================
# 🔹 Confidence Score
# ==========================================================
def confidence_score(similarity, threshold):
    return float(1 / (1 + np.exp(-15 * (similarity - threshold))))

# ==========================================================
# 🔹 MULTI-REFERENCE COMPARE
# ==========================================================
@app.route("/compare-multi", methods=["POST"])
def compare_multi():
    if "query" not in request.files:
        return jsonify({"error": "query image required"}), 400

    if "baselines" not in request.files:
        return jsonify({"error": "baseline images required"}), 400

    query_img = preprocess_signature_file(request.files["query"])
    query_emb = embedding_model.predict(query_img, verbose=0)[0]

    similarities = []

    for file in request.files.getlist("baselines"):
        ref_img = preprocess_signature_file(file)
        ref_emb = embedding_model.predict(ref_img, verbose=0)[0]

        dist = np.linalg.norm(query_emb - ref_emb)
        sim = -dist
        similarities.append(sim)

    best_similarity = float(np.max(similarities))
    best_index = int(np.argmax(similarities))

    match = best_similarity >= STRICT_THRESHOLD
    confidence = confidence_score(best_similarity, STRICT_THRESHOLD)

    return jsonify({
        "match": bool(match),
        "best_similarity": best_similarity,
        "threshold": STRICT_THRESHOLD,
        "confidence": confidence,
        "matched_baseline_index": best_index
    })

# ==========================================================
# 🔹 Extract Embedding (Tetap)
# ==========================================================
@app.route("/extract", methods=["POST"])
def extract():
    if "image" not in request.files:
        return jsonify({"error": "image required"}), 400

    img = preprocess_signature_file(request.files["image"])
    emb = embedding_model.predict(img, verbose=0)[0]

    return jsonify({"embedding": emb.tolist()})

# ==========================================================
# 🔹 Root
# ==========================================================
@app.route("/")
def home():
    return jsonify({
        "message": "Signature Verification API (Multi-Reference Enabled)"
    })

# ==========================================================
# 🔹 Run
# ==========================================================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
