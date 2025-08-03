import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model and scaler
model = joblib.load('flood_probability_model.pkl')
scaler = joblib.load('scaler.pkl')

# Feature names (update if your feature order changes)
feature_names = [
    "MonsoonIntensity", "TopographyDrainage", "RiverManagement", "Deforestation",
    "Urbanization", "ClimateChange", "DamsQuality", "Siltation", "AgriculturalPractices",
    "Encroachments", "IneffectiveDisasterPreparedness", "DrainageSystems", "CoastalVulnerability",
    "Landslides", "Watersheds", "DeterioratingInfrastructure", "PopulationScore", "WetlandLoss",
    "InadequatePlanning", "PoliticalFactors"
]

st.title("Flood Probability Prediction Dashboard")

st.write("Enter the values for each factor to predict the flood probability:")

# Create input widgets for each feature
user_input = []
for feature in feature_names:
    value = st.number_input(f"{feature}", min_value=0.0, max_value=20.0, value=5.0)
    user_input.append(value)

# Predict button
if st.button("Predict Flood Probability"):
    input_df = pd.DataFrame([user_input], columns=feature_names)
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]
    st.success(f"Predicted Flood Probability: {prediction:.3f}")

    # Optional: Show input values
    st.subheader("Input Values")
    st.write(input_df)    