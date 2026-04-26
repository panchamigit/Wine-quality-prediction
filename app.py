import streamlit as st
import numpy as np
import pickle
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

# --- Load model ---
model = pickle.load(open("gb_wine_model.pkl", "rb"))

st.set_page_config(page_title="Wine Quality Prediction", layout="centered")

st.title("🍷 Wine Quality Prediction App")
st.write("Enter wine properties to predict quality")

# --- INPUT FIELDS (11 features) ---
fixed_acidity = st.number_input("Fixed Acidity", 0.0)
volatile_acidity = st.number_input("Volatile Acidity", 0.0)
citric_acid = st.number_input("Citric Acid", 0.0)
residual_sugar = st.number_input("Residual Sugar", 0.0)
chlorides = st.number_input("Chlorides", 0.0)
free_sulfur_dioxide = st.number_input("Free Sulfur Dioxide", 0.0)
total_sulfur_dioxide = st.number_input("Total Sulfur Dioxide", 0.0)
density = st.number_input("Density", 0.0)
pH = st.number_input("pH", 0.0)
sulphates = st.number_input("Sulphates", 0.0)
alcohol = st.number_input("Alcohol", 0.0)

# --- Create input array (ORDER VERY IMPORTANT) ---
input_data = np.array([[fixed_acidity, volatile_acidity, citric_acid,
                        residual_sugar, chlorides, free_sulfur_dioxide,
                        total_sulfur_dioxide, density, pH,
                        sulphates, alcohol]])

# --- Prediction ---
if st.button("Predict Quality"):
    prediction = model.predict(input_data)
    quality = prediction[0]

    st.success(f"🍷 Predicted Wine Quality: {quality:.2f}")

    # Optional interpretation
    if quality >= 7:
        st.success("⭐ Good Quality Wine")
    elif quality >= 5:
        st.warning("⚖️ Average Quality Wine")
    else:
        st.error("❌ Low Quality Wine")
