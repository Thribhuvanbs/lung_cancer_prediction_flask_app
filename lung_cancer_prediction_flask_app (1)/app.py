
from flask import Flask, request, render_template, jsonify
import torch
import joblib
import numpy as np
from model import LungCancerModel

app = Flask(__name__)

# Load model and scaler
scaler = joblib.load("scaler.pkl")
model = LungCancerModel(15)
model.load_state_dict(torch.load("model_weights.pth"))
model.eval()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        feature_order = ["AGE", "GENDER", "SMOKING", "YELLOW_FINGERS", "ANXIETY", "PEER_PRESSURE",
                         "CHRONIC DISEASE", "FATIGUE", "ALLERGY", "WHEEZING", "ALCOHOL CONSUMING",
                         "COUGHING", "SHORTNESS OF BREATH", "SWALLOWING DIFFICULTY", "CHEST PAIN"]
        input_data = [float(request.form[feat]) for feat in feature_order]
        input_scaled = scaler.transform([input_data])
        input_tensor = torch.tensor(input_scaled, dtype=torch.float32)
        with torch.no_grad():
            prob = model(input_tensor).item()
        prediction = "Lung Cancer Detected ✅" if prob > 0.5 else "No Lung Cancer Detected ❌"
        return render_template("index.html", prediction=prediction, probability=f"{prob:.4f}")
    except Exception as e:
        return render_template("index.html", prediction=f"Error: {str(e)}", probability="")

if __name__ == "__main__":
    app.run(debug=True)
