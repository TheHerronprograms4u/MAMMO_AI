import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import time

# Load pipeline + encoder
@st.cache_resource
def load_model():
    pipeline = joblib.load("breast_cancer_cfDNA_pipeline.pkl")
    label_encoder = joblib.load("breast_cancer_cfDNA_labelencoder.pkl")
    return pipeline, label_encoder

def measure_inference_time(sample, n_runs=50):
    pipeline, _ = load_model()
    times = []
    for _ in range(n_runs):
        start = time.time()
        _ = pipeline.predict(pd.DataFrame([sample]))
        end = time.time()
        times.append(end - start)
    return np.mean(times)

# --- Streamlit UI ---
st.title("🔬 MAMMO AI")
st.write("A machine learning tool for predicting breast cancer diagnosis using cfDNA features.")

menu = ["Prediction", "Visualization"]
choice = st.sidebar.radio("Menu", menu)

if choice == "Prediction":
    st.header("Predict New Sample")

    mean_size = st.number_input("Mean Fragment Size", value=0.00)
    meth_index = st.number_input("Methylation Index", value=0.00)
    mut_load = st.number_input("Mutation Load", value=0.00)

    if st.button("Predict Diagnosis"):
        pipeline, label_encoder = load_model()
        new_sample = {
            "Mean Fragment Size": mean_size,
            "Methylation Index": meth_index,
            "Mutation Load": mut_load
        }
        df_sample = pd.DataFrame([new_sample])
        pred = pipeline.predict(df_sample)[0]
        pred_label = label_encoder.inverse_transform([pred])[0]
        pred_probs = pipeline.predict_proba(df_sample)[0]

        st.success(f"Prediction: **{pred_label}**")
        st.write("Class probabilities:")
        st.json(dict(zip(label_encoder.classes_, pred_probs)))

        avg_time = measure_inference_time(new_sample)
        st.info(f"Average inference time: {avg_time:.6f} seconds/sample")

elif choice == "Visualization":
    st.header("Dataset Visualization")
    uploaded_file = st.file_uploader("Upload CSV dataset", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)

        st.subheader("Diagnosis Distribution")
        fig, ax = plt.subplots()
        sns.countplot(x="Diagnosis", data=df, palette="Set2", ax=ax)
        st.pyplot(fig)

        st.subheader("Feature Correlations")
        fig, ax = plt.subplots(figsize=(6,5))
        sns.heatmap(df.drop("Diagnosis", axis=1).corr(), annot=True, cmap="coolwarm", ax=ax)
        st.pyplot(fig)

        st.subheader("Pairplot")
        fig = sns.pairplot(df, hue="Diagnosis", diag_kind="kde", corner=True, palette="husl")
        st.pyplot(fig)
