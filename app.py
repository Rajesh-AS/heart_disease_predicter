import streamlit as st
import numpy as np
import joblib
import os

# -------------------------
# Page Config
# -------------------------
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

st.title("❤️ Heart Disease Prediction App")
st.write("Predict the 10-year risk of heart disease using medical data.")

# -------------------------
# Load Model & Scaler
# -------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "models", "heart_model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "models", "scaler.pkl"))

# -------------------------
# User Inputs
# -------------------------
st.header("🧾 Patient Information")

male = st.selectbox("Gender", ["Female", "Male"])
age = st.number_input("Age", 20, 100, 45)
education = st.selectbox("Education Level", [1, 2, 3, 4])
current_smoker = st.selectbox("Current Smoker", [0, 1])
cigs_per_day = st.number_input("Cigarettes Per Day", 0, 100, 0)
bp_meds = st.selectbox("BP Medication", [0, 1])
prevalent_stroke = st.selectbox("History of Stroke", [0, 1])
prevalent_hyp = st.selectbox("Hypertension", [0, 1])
diabetes = st.selectbox("Diabetes", [0, 1])
tot_chol = st.number_input("Total Cholesterol", 100, 600, 200)
sys_bp = st.number_input("Systolic BP", 80, 250, 120)
dia_bp = st.number_input("Diastolic BP", 50, 150, 80)
bmi = st.number_input("BMI", 10.0, 60.0, 25.0)
heart_rate = st.number_input("Heart Rate", 40, 200, 75)
glucose = st.number_input("Glucose Level", 40, 400, 80)

# Convert gender
male = 1 if male == "Male" else 0

# -------------------------
# Prediction
# -------------------------
if st.button("🔍 Predict"):
    input_data = np.array([[
        male, age, education, current_smoker, cigs_per_day,
        bp_meds, prevalent_stroke, prevalent_hyp, diabetes,
        tot_chol, sys_bp, dia_bp, bmi, heart_rate, glucose
    ]])

    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]

    if prediction == 1:
        st.error("⚠️ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")
