import streamlit as st
import joblib
import pandas as pd
import os
import numpy as np

# --- 1. CONFIGURATION AND MODEL LOADING ---

# Define the full list of features (columns) the model expects *after* one-hot encoding.
# NOTE: This exact list and order MUST match the features used when the model was trained.
# Please check your original training script and adjust the list if necessary.
EXPECTED_COLUMNS = [
    'Runtime_Hours', 'Load_Factor', 'Cycles_Per_Shift', 'Energy_Consumption_kwh',
    'Last_Maintenance_Days', 'Vibration_X_RMS', 'Vibration_Y_RMS', 'Bearing_Temp_C',
    'Hydraulic_Pressure_psi', 'Motor_Current_Amp', 'Noise_dB', 'Oil_Quality_Index',
    'Gearbox_Torque_Nm', 'Latency_ms', 'Control_Unit_Error_Rate', 'Humidity_%',
    'Ambient_Temp_C', 'Cargo_Density_Index',
    # One-Hot Encoded (OHE) Features:
    'Equipment_Type_AGV', 'Equipment_Type_Crane', 'Equipment_Type_Tugger', # Add all types
    'Operator_Shift_Day', 'Operator_Shift_Night', 'Operator_Shift_Swing' # Add all shifts
]

# Path to the model file
MODEL_FILE = 'random_forest_model.joblib'

@st.cache_resource
def load_model(file_path):
    """Loads the model using joblib and handles error if the file is missing."""
    if not os.path.exists(file_path):
        st.error(f"Error: Model file '{file_path}' not found.")
        st.stop()
    try:
        model = joblib.load(file_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.stop()

model = load_model(MODEL_FILE)

# --- 2. STREAMLIT UI LAYOUT ---

st.set_page_config(page_title="Port Zenith Maintenance Predictor", layout="wide")
st.title("⚙️ Equipment Failure Imminent Prediction")
st.markdown("Use the controls below to input current sensor readings and equipment status to predict the likelihood of an imminent failure.")


# --- 3. INPUT GATHERING ---

with st.sidebar:
    st.header("Equipment Details")
    
    # Categorical Inputs
    equipment_type = st.selectbox(
        "Equipment Type",
        options=['Crane', 'AGV', 'Tugger', 'Forklift'], # Use all possible types
        index=0
    )
    operator_shift = st.selectbox(
        "Operator Shift",
        options=['Day', 'Night', 'Swing'],
        index=0
    )

    st.header("Sensor Readings")

    # Group inputs into tabs for better organization
    tab1, tab2, tab3 = st.tabs(["Performance Metrics", "Vibration/Temp", "Fluid/Control"])

    with tab1:
        runtime_hours = st.slider("Runtime Hours", min_value=0.0, max_value=8000.0, value=5500.0, step=10.0)
        load_factor = st.slider("Load Factor", min_value=0.0, max_value=1.0, value=0.6, step=0.01)
        cycles_per_shift = st.slider("Cycles Per Shift", min_value=0, max_value=500, value=300)
        energy_consumption = st.number_input("Energy Consumption (kwh)", min_value=10.0, max_value=100.0, value=50.0)
        last_maintenance_days = st.number_input("Days Since Last Maintenance", min_value=0, max_value=365, value=90)
        cargo_density_index = st.number_input("Cargo Density Index", min_value=0.0, max_value=3.0, value=1.0, format="%.2f")

    with tab2:
        vibration_x = st.number_input("Vibration X RMS", min_value=1.0, max_value=10.0, value=5.0, format="%.2f")
        vibration_y = st.number_input("Vibration Y RMS", min_value=1.0, max_value=10.0, value=5.0, format="%.2f")
        bearing_temp = st.number_input("Bearing Temp (°C)", min_value=50.0, max_value=100.0, value=75.0, format="%.1f")
        ambient_temp = st.number_input("Ambient Temp (°C)", min_value=10.0, max_value=50.0, value=30.0, format="%.1f")
        humidity = st.number_input("Humidity (%)", min_value=10.0, max_value=100.0, value=70.0, format="%.1f")

    with tab3:
        hydraulic_pressure = st.number_input("Hydraulic Pressure (psi)", min_value=1000.0, max_value=2000.0, value=1500.0, step=10.0)
        motor_current = st.number_input("Motor Current (Amp)", min_value=50.0, max_value=150.0, value=100.0, step=1.0)
        noise_db = st.number_input("Noise (dB)", min_value=70.0, max_value=100.0, value=85.0, step=0.1)
        oil_quality_index = st.number_input("Oil Quality Index", min_value=1.0, max_value=10.0, value=5.0, format="%.2f")
        gearbox_torque = st.number_input("Gearbox Torque (Nm)", min_value=2500.0, max_value=4000.0, value=3200.0, step=10.0)
        latency_ms = st.number_input("Latency (ms)", min_value=10, max_value=200, value=50)
        control_unit_error_rate = st.number_input("Control Unit Error Rate", min_value=0.0, max_value=0.1, value=0.02, format="%.4f")


# Create a dictionary from the collected inputs (excluding OHE fields)
input_data = {
    'Runtime_Hours': runtime_hours,
    'Load_Factor': load_factor,
    'Cycles_Per_Shift': cycles_per_shift,
    'Energy_Consumption_kwh': energy_consumption,
    'Last_Maintenance_Days': last_maintenance_days,
    'Vibration_X_RMS': vibration_x,
    'Vibration_Y_RMS': vibration_y,
    'Bearing_Temp_C': bearing_temp,
    'Hydraulic_Pressure_psi': hydraulic_pressure,
    'Motor_Current_Amp': motor_current,
    'Noise_dB': noise_db,
    'Oil_Quality_Index': oil_quality_index,
    'Gearbox_Torque_Nm': gearbox_torque,
    'Latency_ms': latency_ms,
    'Control_Unit_Error_Rate': control_unit_error_rate,
    'Humidity_%': humidity,
    'Ambient_Temp_C': ambient_temp,
    'Operator_Shift': operator_shift,
    'Equipment_Type': equipment_type,
    'Cargo_Density_Index': cargo_density_index
}

# --- 4. PREDICTION LOGIC ---

if st.button("Predict Failure Risk", type="primary"):
    # Convert input to a DataFrame
    input_df = pd.DataFrame([input_data])

    # Apply One-Hot Encoding (OHE)
    # The get_dummies function creates new columns for the categorical data
    input_df_encoded = pd.get_dummies(input_df, columns=['Equipment_Type', 'Operator_Shift'], drop_first=False)

    # Reindex and align columns: This is the critical step to ensure the input data 
    # has the exact same columns in the exact same order as the training data.
    # Missing columns (which happen when a type/shift isn't selected) are filled with 0.
    final_df = input_df_encoded.reindex(columns=EXPECTED_COLUMNS, fill_value=0)

    # Ensure all data types are correct (especially if model was trained on floats)
    final_df = final_df.astype(float)
    
    try:
        # Make the prediction
        # For a classifier, predict_proba gives the probabilities for each class (0 and 1)
        prediction_proba = model.predict_proba(final_df)[:, 1][0] # Probability of Class 1 (Failure)
        prediction_class = model.predict(final_df)[0]
        
        st.subheader("Prediction Result")
        
        # Display the probability
        risk_level = prediction_proba * 100
        st.metric(label="Probability of Imminent Failure", value=f"{risk_level:.2f}%")

        if prediction_class == 1:
            st.error("🚨 HIGH RISK: Failure is predicted to be imminent. Immediate action is recommended.")
            st.info("Predicted required spare part: (Model cannot predict the part, check `Required_Spare_Part` in training data for context)")
        else:
            st.success("✅ LOW RISK: System status is stable. Continue monitoring.")
        
        st.caption(f"Raw Prediction (0=Stable, 1=Failure): {prediction_class}")

    except Exception as e:
        st.error(f"An error occurred during prediction. Check your model's expected features. Error: {e}")