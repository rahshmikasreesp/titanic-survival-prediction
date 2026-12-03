
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢"
)

# App title
st.title("🚢 Titanic Survival Prediction")
st.write("Predict passenger survival using Machine Learning.")

# Feature order
FEATURES = ["pclass", "sex", "age", "fare"]

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

# User inputs
pclass = st.selectbox("Passenger Class", [1, 2, 3])

sex = st.radio("Gender", ["Female", "Male"])

age = st.slider("Age", 1, 80, 30)

fare = st.slider("Fare", 0, 500, 30)

# Prediction button
if st.button("Predict Survival"):

    try:
        model = load_model()

        sex_value = 1 if sex == "Female" else 0

        input_data = pd.DataFrame(
            [[pclass, sex_value, age, fare]],
            columns=FEATURES
        )

        prediction = model.predict(input_data)[0]

        probability = model.predict_proba(input_data)[0][1]

        st.metric(
            "Estimated Survival Chance",
            f"{probability:.0%}"
        )

        if prediction == 1:
            st.success("Prediction: Passenger may survive!")
        else:
            st.error("Prediction: Passenger may not survive.")

    except FileNotFoundError:
        st.error("Model file is missing. Please upload model.joblib.")

st.caption("Educational Machine Learning Project using Titanic Dataset.")
