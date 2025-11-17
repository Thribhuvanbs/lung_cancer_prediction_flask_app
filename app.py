import streamlit as st
import torch
import pickle
import numpy as np

# 1. Load scaler and model
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

class LungCancerModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        # Define layers exactly like in your original model.py
        self.fc1 = torch.nn.Linear(10, 16)  # change input size as per your features
        self.fc2 = torch.nn.Linear(16, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))
        return x

model = LungCancerModel()
model.load_state_dict(torch.load("model_weights.pth", map_location=torch.device("cpu")))
model.eval()

# 2. Streamlit UI
st.title("Lung Cancer Prediction")
st.write("Enter your details below to predict the chances of lung cancer.")

# Example input fields (replace with your real features)
age = st.number_input("Age", min_value=1, max_value=120, value=30)
smoking = st.selectbox("Smoking", ["No", "Yes"])
yellow_fingers = st.selectbox("Yellow Fingers", ["No", "Yes"])
anxiety = st.selectbox("Anxiety", ["No", "Yes"])
peer_pressure = st.selectbox("Peer Pressure", ["No", "Yes"])
chronic_disease = st.selectbox("Chronic Disease", ["No", "Yes"])
fatigue = st.selectbox("Fatigue", ["No", "Yes"])
allergy = st.selectbox("Allergy", ["No", "Yes"])
wheezing = st.selectbox("Wheezing", ["No", "Yes"])
alcohol = st.selectbox("Alcohol Consuming", ["No", "Yes"])

if st.button("Predict"):
    # 3. Convert inputs to numeric feature vector
    def bin_val(x): return 1 if x == "Yes" else 0

    features = np.array([
        age,
        bin_val(smoking),
        bin_val(yellow_fingers),
        bin_val(anxiety),
        bin_val(peer_pressure),
        bin_val(chronic_disease),
        bin_val(fatigue),
        bin_val(allergy),
        bin_val(wheezing),
        bin_val(alcohol)
    ], dtype=float).reshape(1, -1)

    # 4. Scale & predict
    features_scaled = scaler.transform(features)
    with torch.no_grad():
        tensor_x = torch.tensor(features_scaled, dtype=torch.float32)
        output = model(tensor_x).item()

    prob = output  # since sigmoid output between 0 and 1
    st.write(f"Predicted probability of lung cancer: **{prob:.2f}**")

    if prob > 0.5:
        st.error("High risk of lung cancer. Please consult a doctor.")
    else:
        st.success("Low risk of lung cancer based on the model.")
