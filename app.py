
import streamlit as st
import pandas as pd
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="Dry Bean Classifier",
    page_icon="🌱",
    layout="wide"
)

st.title("🌱 Dry Bean Classification")
st.write("Machine Learning based Dry Bean variety prediction")

# Model folder
MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "model"))

# Load models
models = {
    "Logistic Regression": joblib.load(
        os.path.join(MODEL_DIR, "logistic_regression.pkl")
    ),
    "Decision Tree": joblib.load(
        os.path.join(MODEL_DIR, "decision_tree.pkl")
    ),
    "KNN": joblib.load(
        os.path.join(MODEL_DIR, "knn.pkl")
    ),
    "Naive Bayes": joblib.load(
        os.path.join(MODEL_DIR, "naive_bayes.pkl")
    ),
    "Random Forest": joblib.load(
        os.path.join(MODEL_DIR, "random_forest.pkl")
    )
}

# Load scaler
scaler = joblib.load(
    os.path.join(MODEL_DIR, "scaler.pkl")
)

# Model selection
st.subheader("Select Machine Learning Model")

model_name = st.selectbox(
    "Choose a model",
    list(models.keys())
)

# Feature names
features = [
    "Area",
    "Perimeter",
    "MajorAxisLength",
    "MinorAxisLength",
    "AspectRation",
    "Eccentricity",
    "ConvexArea",
    "EquivDiameter",
    "Extent",
    "Solidity",
    "roundness",
    "Compactness",
    "ShapeFactor1",
    "ShapeFactor2",
    "ShapeFactor3",
    "ShapeFactor4"
]

# Input section
st.subheader("Enter Bean Measurements")

inputs = {}

for feature in features:
    inputs[feature] = st.number_input(
        feature,
        value=0.0,
        format="%.6f"
    )

# Prediction
if st.button("Predict Bean Class"):

    input_data = pd.DataFrame([inputs])

    # Scale input data
    input_scaled = scaler.transform(input_data)

    # Select model
    model = models[model_name]

    # Prediction
    prediction = model.predict(input_scaled)[0]

    st.success(
        f"Predicted Dry Bean Class: {prediction}"
    )

    # Prediction probabilities
    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(
            input_scaled
        )[0]

        class_names = model.classes_

        probability_df = pd.DataFrame({
            "Class": class_names,
            "Probability": probabilities
        })

        probability_df["Probability"] = (
            probability_df["Probability"] * 100
        ).round(2)

        st.subheader("Prediction Probabilities")

        st.dataframe(
            probability_df.sort_values(
                "Probability",
                ascending=False
            ),
            use_container_width=True
        )
