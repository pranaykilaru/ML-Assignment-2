import streamlit as st
import pandas as pd
import joblib
import os

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="Dry Bean Classifier",
    page_icon="🌱",
    layout="wide"
)

st.title("🌱 Dry Bean Classification")
st.write("Machine Learning based Dry Bean variety prediction")


# ---------------------------------------------------------
# MODEL DIRECTORY
# ---------------------------------------------------------

MODEL_DIR = os.path.join(
    os.path.dirname(__file__),
    "model"
)


# ---------------------------------------------------------
# LOAD MODELS
# ---------------------------------------------------------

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


# ---------------------------------------------------------
# LOAD SCALER
# ---------------------------------------------------------

scaler = joblib.load(
    os.path.join(MODEL_DIR, "scaler.pkl")
)


# ---------------------------------------------------------
# FEATURE NAMES
# ---------------------------------------------------------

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


# =========================================================
# SECTION 1 — MANUAL PREDICTION
# =========================================================

st.header("1. Individual Bean Prediction")

st.subheader("Select Machine Learning Model")

model_name = st.selectbox(
    "Choose a model",
    list(models.keys())
)

st.subheader("Enter Bean Measurements")

inputs = {}

for feature in features:
    inputs[feature] = st.number_input(
        feature,
        value=0.0,
        format="%.6f"
    )


if st.button("Predict Bean Class"):

    input_data = pd.DataFrame([inputs])

    input_scaled = scaler.transform(input_data)

    model = models[model_name]

    prediction = model.predict(input_scaled)[0]

    st.success(
        f"Predicted Dry Bean Class: {prediction}"
    )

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
            width="stretch"
        )


# =========================================================
# SECTION 2 — TEST DATA EVALUATION
# =========================================================

st.divider()

st.header("2. Test Data Model Evaluation")

st.write(
    "Upload the test dataset to evaluate the performance "
    "of all classification models."
)

uploaded_file = st.file_uploader(
    "Upload test_data.csv",
    type=["csv"]
)


if uploaded_file is not None:

    try:

        test_data = pd.read_csv(uploaded_file)

        st.success(
            f"Test dataset loaded successfully: "
            f"{test_data.shape[0]} rows × {test_data.shape[1]} columns"
        )

        # Check Class column
        if "Class" not in test_data.columns:

            st.error(
                "The uploaded CSV must contain a 'Class' column."
            )

        else:

            # -------------------------------------------------
            # PREPARE TEST DATA
            # -------------------------------------------------

            X_test = test_data.drop(columns=["Class"])
            y_test = test_data["Class"]

            # Make sure feature order matches training
            missing_features = [
                feature
                for feature in features
                if feature not in X_test.columns
            ]

            if missing_features:

                st.error(
                    "Missing required features: "
                    + ", ".join(missing_features)
                )

            else:

                X_test = X_test[features]

                X_test_scaled = scaler.transform(X_test)


                # -------------------------------------------------
                # MODEL EVALUATION
                # -------------------------------------------------

                results = []

                all_predictions = {}

                for name, model in models.items():

                    y_pred = model.predict(
                        X_test_scaled
                    )

                    all_predictions[name] = y_pred

                    accuracy = accuracy_score(
                        y_test,
                        y_pred
                    )

                    precision = precision_score(
                        y_test,
                        y_pred,
                        average="weighted",
                        zero_division=0
                    )

                    recall = recall_score(
                        y_test,
                        y_pred,
                        average="weighted",
                        zero_division=0
                    )

                    f1 = f1_score(
                        y_test,
                        y_pred,
                        average="weighted",
                        zero_division=0
                    )

                    mcc = matthews_corrcoef(
                        y_test,
                        y_pred
                    )

                    # AUC
                    auc = None

                    if hasattr(model, "predict_proba"):

                        try:

                            y_proba = model.predict_proba(
                                X_test_scaled
                            )

                            auc = roc_auc_score(
                                y_test,
                                y_proba,
                                multi_class="ovr",
                                average="weighted",
                                labels=model.classes_
                            )

                        except Exception:
                            auc = None

                    results.append({
                        "Model": name,
                        "Accuracy": accuracy,
                        "AUC": auc,
                        "Precision": precision,
                        "Recall": recall,
                        "F1 Score": f1,
                        "MCC": mcc
                    })


                # -------------------------------------------------
                # COMPARISON TABLE
                # -------------------------------------------------

                st.subheader(
                    "Model Performance Comparison"
                )

                results_df = pd.DataFrame(results)

                display_df = results_df.copy()

                metric_columns = [
                    "Accuracy",
                    "AUC",
                    "Precision",
                    "Recall",
                    "F1 Score",
                    "MCC"
                ]

                for column in metric_columns:

                    display_df[column] = display_df[
                        column
                    ].round(4)

                st.dataframe(
                    display_df,
                    width="stretch",
                    hide_index=True
                )


                # -------------------------------------------------
                # BEST MODEL
                # -------------------------------------------------

                best_model_row = results_df.loc[
                    results_df["F1 Score"].idxmax()
                ]

                st.success(
                    f"Overall Winner: "
                    f"{best_model_row['Model']} "
                    f"(F1 Score = "
                    f"{best_model_row['F1 Score']:.4f})"
                )


                # -------------------------------------------------
                # SELECT MODEL FOR DETAILED EVALUATION
                # -------------------------------------------------

                st.subheader(
                    "Detailed Evaluation"
                )

                evaluation_model = st.selectbox(
                    "Select model for detailed evaluation",
                    list(models.keys()),
                    key="evaluation_model"
                )

                selected_predictions = all_predictions[
                    evaluation_model
                ]


                # -------------------------------------------------
                # METRICS
                # -------------------------------------------------

                selected_row = results_df[
                    results_df["Model"] == evaluation_model
                ].iloc[0]

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Accuracy",
                    f"{selected_row['Accuracy']:.4f}"
                )

                col2.metric(
                    "AUC",
                    (
                        f"{selected_row['AUC']:.4f}"
                        if pd.notna(selected_row["AUC"])
                        else "N/A"
                    )
                )

                col3.metric(
                    "MCC",
                    f"{selected_row['MCC']:.4f}"
                )


                col4, col5, col6 = st.columns(3)

                col4.metric(
                    "Precision",
                    f"{selected_row['Precision']:.4f}"
                )

                col5.metric(
                    "Recall",
                    f"{selected_row['Recall']:.4f}"
                )

                col6.metric(
                    "F1 Score",
                    f"{selected_row['F1 Score']:.4f}"
                )


                # -------------------------------------------------
                # CLASSIFICATION REPORT
                # -------------------------------------------------

                st.subheader(
                    "Classification Report"
                )

                report = classification_report(
                    y_test,
                    selected_predictions,
                    output_dict=True,
                    zero_division=0
                )

                report_df = pd.DataFrame(
                    report
                ).transpose()

                st.dataframe(
                    report_df.round(4),
                    width="stretch"
                )


                # -------------------------------------------------
                # CONFUSION MATRIX
                # -------------------------------------------------

                st.subheader(
                    "Confusion Matrix"
                )

                cm = confusion_matrix(
                    y_test,
                    selected_predictions,
                    labels=models[
                        evaluation_model
                    ].classes_
                )

                cm_df = pd.DataFrame(
                    cm,
                    index=models[
                        evaluation_model
                    ].classes_,
                    columns=models[
                        evaluation_model
                    ].classes_
                )

                st.dataframe(
                    cm_df,
                    width="stretch"
                )


                # -------------------------------------------------
                # TEST DATA PREVIEW
                # -------------------------------------------------

                with st.expander(
                    "View uploaded test data"
                ):

                    st.dataframe(
                        test_data.head(20),
                        width="stretch"
                    )

    except Exception as e:

        st.error(
            f"Unable to evaluate the uploaded dataset: {e}"
        )
