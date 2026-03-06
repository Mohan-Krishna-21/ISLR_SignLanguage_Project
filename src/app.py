import tensorflow as tf
import numpy as np
from flask import Flask, render_template, request
from PIL import Image

app = Flask(__name__)

model = tf.keras.models.load_model("isl_model.h5")

CLASS_NAMES = ["5", "6", "7", "8", "9"]

def preprocess(img):
    img = img.resize((224, 224))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None

    if request.method == "POST":
        file = request.files["image"]
        image = Image.open(file).convert("RGB")

        img = preprocess(image)
        preds = model.predict(img)
        idx = np.argmax(preds)

        prediction = CLASS_NAMES[idx]
        confidence = round(float(preds[0][idx]) * 100, 2)

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence
    )

if __name__ == "__main__":
    app.run(debug=True)
