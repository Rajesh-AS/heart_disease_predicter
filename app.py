import streamlit as st
import numpy as np
import joblib
import os

# -------------------------
# Page Config
# -------------------------
st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️")

st.title("❤️ Heart Disease Prediction App")
st.write("Predict 10-year heart disease risk using medical parameters")

# -------------------------
# Safe Paths (ROOT FOLDER)
# -------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "heart_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")

# -------------------------
# Load Model & Scaler
# -------------------------
try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    st.success("✅ Model loaded successfully")
except Exception as e:
    st.error(f"❌ Error loading model files: {e}")
    st.stop()

# -------------------------
# User Inputs
# -------------------------
male = st.selectbox("Male", [0, 1])
age = st.number_input("Age", 20, 100, 45)
education = st.number_input("Education Level", 1, 4, 2)
currentSmoker = st.selectbox("Current Smoker", [0, 1])
cigsPerDay = st.number_input("Cigarettes Per Day", 0, 60, 0)
BPMeds = st.selectbox("BP Medication", [0, 1])
prevalentStroke = st.selectbox("Previous Stroke", [0, 1])
prevalentHyp = st.selectbox("Hypertension", [0, 1])
diabetes = st.selectbox("Diabetes", [0, 1])
totChol = st.number_input("Total Cholesterol", 100, 400, 200)
sysBP = st.number_input("Systolic BP", 90, 250, 120)
diaBP = st.number_input("Diastolic BP", 60, 150, 80)
BMI = st.number_input("BMI", 10.0, 60.0, 25.0)
heartRate = st.number_input("Heart Rate", 40, 150, 75)
glucose = st.number_input("Glucose Level", 40, 300, 90)

# -------------------------
# Prediction
# -------------------------
if st.button("Predict Heart Disease"):
    input_data = np.array([[male, age, education, currentSmoker, cigsPerDay,
                            BPMeds, prevalentStroke, prevalentHyp, diabetes,
                            totChol, sysBP, diaBP, BMI, heartRate, glucose]])

    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]

    if prediction == 1:
        st.error("❤️ Heart Disease Risk Detected")
    else:
        st.success("✅ No Heart Disease Risk Detected")
