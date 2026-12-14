
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# Load model
project = joblib.load("models.joblib")

models = project["models"]
features = project["feature_names"]
ranges = project["feature_ranges"]
results = project["results"]
top_features = project["top_features"]

st.set_page_config(
    page_title="Heart Disease AI",
    page_icon="❤️",
    layout="wide"
)

st.title("❤️ Heart Disease Prediction System")

st.write(
    "Machine Learning application for "
    "Heart Disease Classification."
)

st.warning(
    "Educational project only. "
    "This application is not a medical diagnosis."
)

# Sidebar
st.sidebar.title("Project Settings")

st.sidebar.write("Project: Heart Disease Prediction")
st.sidebar.write("Student: Your Name")

model_name = st.sidebar.selectbox(
    "Select Model",
    list(models.keys())
)

model = models[model_name]

# Patient inputs
st.header("Patient Medical Information")

inputs = {}

with st.form("patient_form"):

    col1, col2 = st.columns(2)

    for i, feature in enumerate(features):

        current_col = col1 if i % 2 == 0 else col2

        info = ranges[feature]

        with current_col:

            inputs[feature] = st.number_input(
                feature,
                min_value=float(info["min"]),
                max_value=float(info["max"]),
                value=float(info["median"]),
                step=0.1
            )

    submitted = st.form_submit_button(
        "Predict Heart Disease"
    )

if submitted:

    patient = pd.DataFrame(
        [inputs],
        columns=features
    )

    prediction = model.predict(patient)[0]

    probability = model.predict_proba(patient)[0][1]

    st.header("Prediction Result")

    if prediction == 1:
        st.error("Prediction: Heart Disease")
    else:
        st.success("Prediction: No Heart Disease")

    st.metric(
        "Estimated Probability of Class 1",
        f"{probability * 100:.2f}%"
    )

    st.progress(float(probability))

    st.caption(
        "This probability is a model estimate, "
        "not a clinical risk assessment."
    )

# Model comparison
st.divider()

st.header("Model Comparison")

comparison = pd.DataFrame(results)

st.dataframe(
    comparison,
    use_container_width=True
)

fig, ax = plt.subplots(figsize=(8, 4))

ax.bar(
    comparison["Model"],
    comparison["Accuracy"]
)

ax.set_title("Model Accuracy Comparison")
ax.set_ylabel("Accuracy")
ax.set_ylim(0, 1)

plt.xticks(rotation=15)

st.pyplot(fig)

# Important features
st.header("Top 3 Important Features")

for feature in top_features:
    st.write("•", feature)

# CSV prediction
st.divider()

st.header("Multiple Patient Predictions")

uploaded_file = st.file_uploader(
    "Upload CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    new_data = pd.read_csv(uploaded_file)

    missing_columns = [
        col for col in features
        if col not in new_data.columns
    ]

    if missing_columns:

        st.error(
            "Missing columns: "
            + ", ".join(missing_columns)
        )

    else:

        try:

            patient_data = new_data[features].copy()

            for col in features:
                patient_data[col] = pd.to_numeric(
                    patient_data[col],
                    errors="coerce"
                )

            predictions = model.predict(patient_data)

            probabilities = model.predict_proba(
                patient_data
            )[:, 1]

            new_data["Prediction"] = predictions

            new_data["Probability"] = probabilities

            st.success("Predictions completed!")

            st.dataframe(
                new_data,
                use_container_width=True
            )

            csv = new_data.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download Results CSV",
                data=csv,
                file_name="heart_predictions.csv",
                mime="text/csv"
            )

        except Exception as e:

            st.error(f"Prediction error: {e}")
            
