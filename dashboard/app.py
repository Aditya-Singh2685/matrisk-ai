import streamlit as st
import pandas as pd
import joblib

# Load Model
model = joblib.load(
    "src/model/saved_models/material_stability_model.pkl"
)

st.sidebar.title("MatRisk AI")
st.sidebar.write("AI-Powered Material Stability Prediction")

st.title("MatRisk AI Dashboard")

st.write("Predict Material Stability Using AI")

# User Inputs
formation_energy = st.number_input(
    "Formation Energy per Atom (eV)",
    value=-1.0
)

energy_above_hull = st.number_input(
    "Energy Above Hull (eV)",
    value=0.1
)

band_gap = st.number_input(
    "Band Gap (eV)",
    value=1.0
)

bulk_modulus = st.number_input(
    "Bulk Modulus (GPa)",
    value=100.0
)

shear_modulus = st.number_input(
    "Shear Modulus (GPa)",
    value=50.0
)

density = st.number_input(
    "Density (g/cm3)",
    value=5.0
)

melting_point = st.number_input(
    "Melting Point (K)",
    value=1000.0
)

# Engineered Features
material_risk_score = (
    energy_above_hull * 0.4 +
    (1 / (bulk_modulus + 1)) * 0.3 +
    (1 / (melting_point + 1)) * 0.3
)

mechanical_strength_index = (
    bulk_modulus + shear_modulus
) / 2

thermal_stability_score = (
    melting_point /
    (energy_above_hull + 1)
)

# Prediction Button
if st.button("Predict Stability"):

    input_data = pd.DataFrame([[ 
        formation_energy,
        energy_above_hull,
        band_gap,
        bulk_modulus,
        shear_modulus,
        density,
        melting_point,
        material_risk_score,
        mechanical_strength_index,
        thermal_stability_score
    ]], columns=[
        'formation_energy_per_atom_eV',
        'energy_above_hull_eV',
        'band_gap_eV',
        'bulk_modulus_GPa',
        'shear_modulus_GPa',
        'density_g_cm3',
        'melting_point_K',
        'material_risk_score',
        'mechanical_strength_index',
        'thermal_stability_score'
    ])

    prediction = model.predict(input_data)

    probability = model.predict_proba(input_data)[0]

    if prediction[0] == 1:
        st.success("Material is Stable")
        st.write(f"Confidence: {probability[1]*100:.2f}%")

    else:
        st.error("Material is Unstable")
        st.write(f"Confidence: {probability[0]*100:.2f}%")

    st.write(f"Material Risk Score: {material_risk_score:.4f}")

    st.progress(float(probability[1]))
    
    if prediction[0] == 1:
        st.success("LOW RISK MATERIAL")
    else:
        st.error("HIGH RISK MATERIAL")