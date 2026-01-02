import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# -------------------------
# Paths
# -------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "framingham_heart_disease.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

# -------------------------
# Load Dataset
# -------------------------
df = pd.read_csv(DATA_PATH)

# -------------------------
# Handle Missing Values
# -------------------------
df.fillna(df.mean(), inplace=True)

# -------------------------
# Features & Target
# -------------------------
X = df.drop("TenYearCHD", axis=1)
y = df["TenYearCHD"]

# -------------------------
# Train-Test Split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------
# Scaling
# -------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -------------------------
# Train Model
# -------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

# -------------------------
# Evaluation
# -------------------------
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print(f"✅ Model Accuracy: {accuracy:.2f}")

# -------------------------
# Save Model & Scaler
# -------------------------
joblib.dump(model, os.path.join(MODEL_DIR, "heart_model.pkl"))
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))

print("✅ Model & Scaler saved successfully")
import os
import joblib

# create models folder if not exists
os.makedirs("models", exist_ok=True)

# save model
joblib.dump(model, "models/heart_model.pkl")

print("✅ heart_model.pkl saved successfully")
