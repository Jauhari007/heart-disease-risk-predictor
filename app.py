import os
import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

ROOT = os.path.dirname(__file__)
MODEL_PATH = os.path.join(ROOT, "models", "model.joblib")
DATA_PATH = os.path.join(ROOT, "data", "heart_disease_combined.csv")

st.set_page_config(page_title="Heart Disease Risk Predictor")

st.title("Heart Disease Risk Predictor")

if not os.path.exists(MODEL_PATH):
    st.warning("Model not found. Run `python src/train.py` first to train and save the model.")
else:
    artefact = joblib.load(MODEL_PATH)
    pipeline = artefact["pipeline"]
    model = artefact["model"]

    # Load dataset to show sample inputs
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["target"]) if "target" in df.columns else df

    st.sidebar.header("Input: choose a sample or enter custom values")
    sample_idx = st.sidebar.number_input("Sample index", min_value=0, max_value=max(0, len(X)-1), value=0)

    if st.sidebar.button("Use sample from dataset"):
        input_row = X.iloc[[sample_idx]]
    else:
        # Build input form with default from first row
        input_row = X.iloc[[0]].copy()
        for col in X.columns:
            val = st.sidebar.text_input(col, str(float(input_row.iloc[0][col])))
            try:
                input_row.iloc[0][col] = float(val)
            except Exception:
                input_row.iloc[0][col] = val

    st.subheader("Input features")
    st.write(input_row)

    X_proc = pipeline.transform(input_row)
    proba = model.predict_proba(X_proc)[0, 1]
    pred = int(model.predict(X_proc)[0])

    st.metric("Predicted risk (probability)", f"{proba:.3f}")
    st.metric("Predicted class (1 = disease)", str(pred))

    st.subheader("SHAP explanation for this prediction")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_proc)

    # For binary models shap_values may be list [neg, pos]
    try:
        vals = shap_values[1]
    except Exception:
        vals = shap_values

    # Plot a bar chart of absolute shap values for the instance
    abs_vals = abs(vals).ravel()
    feat_names = X.columns
    fig, ax = plt.subplots(figsize=(8, 4))
    sorted_idx = abs_vals.argsort()[::-1]
    ax.barh(feat_names[sorted_idx], abs_vals[sorted_idx])
    ax.set_xlabel("|SHAP value|")
    st.pyplot(fig)

    st.caption("SHAP values computed with TreeExplainer. Use `src/train.py` to regenerate model/SHAP artifacts.")
