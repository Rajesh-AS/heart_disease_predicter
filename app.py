import os
import numpy as np
import joblib
from flask import Flask, render_template, request

app = Flask(__name__)

# Base directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load model & scaler
model = joblib.load(os.path.join(BASE_DIR, "heart_model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # EXACT 15 FEATURES (same order as training)
        features = [
            float(request.form["male"]),
            float(request.form["age"]),
            float(request.form["education"]),
            float(request.form["currentSmoker"]),
            float(request.form["cigsPerDay"]),
            float(request.form["BPMeds"]),
            float(request.form["prevalentStroke"]),
            float(request.form["prevalentHyp"]),
            float(request.form["diabetes"]),
            float(request.form["totChol"]),
            float(request.form["sysBP"]),
            float(request.form["diaBP"]),
            float(request.form["BMI"]),
            float(request.form["heartRate"]),
            float(request.form["glucose"])
        ]

        # Scale input
        scaled_input = scaler.transform([features])

        # Prediction
        prediction = model.predict(scaled_input)[0]

        result = "❤️ Heart Disease Risk Detected" if prediction == 1 else "✅ No Heart Disease Risk"

        return render_template("index.html", prediction_text=result)

    except Exception as e:
        return render_template("index.html", prediction_text=f"Error: {e}")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)

