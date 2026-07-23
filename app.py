import os
import json
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from PIL import Image

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

import os
# Base directory of the current script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load the trained model and class indices
model_error = None
try:
    model_path = os.path.join(BASE_DIR, "model", "efficientnet_lung_cancer.keras")
    class_indices_path = os.path.join(BASE_DIR, "model", "class_indices.json")
    model = tf.keras.models.load_model(model_path)
    with open(class_indices_path, "r") as f:
        class_indices = json.load(f)
except Exception as e:
    model_error = str(e)
    print(f"Warning: Could not load model or class indices. Error: {e}")
    model = None
    class_indices = {}

IMG_SIZE = 224  # EfficientNetB0 uses 224x224 by default

def load_and_preprocess_image(image_path):
    """Preprocess the image according to EfficientNetB0 requirements."""
    img = Image.open(image_path).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img, dtype=np.float32)

    # Preprocessing (EfficientNetB0 expects inputs in 0-255 range, no manual rescaling usually needed as layer does it, 
    # but we ensure format is float32)
    return np.expand_dims(img_array, axis=0)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if not model or not class_indices:
        error_msg = f"Model not loaded. Please train the model using the provided notebook first. Error details: {model_error}" if model_error else "Model not loaded. Please train the model using the provided notebook first."
        return error_msg

    if "image" not in request.files:
        return "No file uploaded"

    file = request.files["image"]

    if file.filename == "":
        return "Please select an image first"

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    # Preprocess and Predict
    img_array = load_and_preprocess_image(filepath)
    predictions = model.predict(img_array)

    predicted_class_index = np.argmax(predictions[0])
    confidence = float(np.max(predictions[0])) * 100

    label = class_indices.get(str(predicted_class_index), "Unknown")

    # Get Top 3 Predictions
    top3_indices = np.argsort(predictions[0])[-3:][::-1]
    top3 = [
        {
            "name": class_indices.get(str(idx), "Unknown"),
            "confidence": round(float(predictions[0][idx]) * 100, 2)
        }
        for idx in top3_indices
    ]

    # Use forward slashes for URL compatibility on all platforms
    image_url = filepath.replace("\\", "/")

    return render_template(
        "result.html",
        image_path=image_url,
        prediction=label,
        confidence=round(confidence, 2),
        top3=top3
    )

if __name__ == "__main__":
    app.run(debug=True)
