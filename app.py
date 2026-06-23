import streamlit as st
import pandas as pd
import joblib

# Load pipeline
pipeline = joblib.load("accident_pipeline.joblib")

st.title("Accident Prediction Demo 🚦")

# Collect inputs
speed = st.number_input("Vehicle Speed Limit (km/h)", min_value=0, max_value=200, value=60)
traffic_density = st.selectbox("Traffic Density", ["Low", "Medium", "High"])
road_condition = st.selectbox("Road Condition", ["Dry", "Wet", "Snowy"])
time_of_day = st.selectbox("Time of Day", ["Morning", "Afternoon", "Evening", "Night"])
weather = st.selectbox("Weather", ["Sunny","Rainy","Foggy","Clear"])
road_type = st.selectbox("Road Type", ["Highway","City Road","Rural Road"])
vehicle_type = st.selectbox("Vehicle Type", ["Car","Bike","Truck"])
road_light = st.selectbox("Road Light Condition", ["Daylight","Streetlight","Dark"])
driver_age = st.number_input("Driver Age", min_value=18, max_value=80, value=30)
driver_experience = st.number_input("Driver Experience (years)", min_value=0, max_value=60, value=5)
driver_alcohol = st.selectbox("Driver Alcohol", [0,1])
accident_severity = st.selectbox("Accident Severity", ["Minor","Major"])
num_vehicles = st.number_input("Number of Vehicles", min_value=1, max_value=10, value=1)

# Build dataframe with same columns as training
input_df = pd.DataFrame([{
    "Speed_Limit": speed,
    "Number_of_Vehicles": num_vehicles,
    "Driver_Age": driver_age,
    "Driver_Experience": driver_experience,
    "Weather": weather,
    "Road_Type": road_type,
    "Time_of_Day": time_of_day,
    "Driver_Alcohol": driver_alcohol,
    "Accident_Severity": accident_severity,
    "Road_Condition": road_condition,
    "Vehicle_Type": vehicle_type,
    "Road_Light_Condition": road_light
}])

# Predict
if st.button("Predict Accident Risk"):
    prediction = pipeline.predict(input_df)[0]
    prob = pipeline.predict_proba(input_df)[0][1] * 100
    if prediction == 1:
        st.error(f"⚠️ Accident Risk Detected! (Risk Probability: {prob:.2f}%)")
    else:
        st.success(f"✅ Safe Condition (Risk Probability: {prob:.2f}%)")
