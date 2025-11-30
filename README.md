# Heart Disease Risk Predictor

This project downloads public UCI Heart Disease 'processed' datasets, combines them (>=500 samples), trains a LightGBM classifier, provides SHAP explanations, and exposes a Streamlit UI for inference and explanation.

**Dataset source**: UCI Machine Learning Repository — Heart Disease Database (processed.* files):
- http://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/

**Privacy & Ethics**: This project uses only public, anonymized datasets from UCI. No personal identifiers are present. Use of the dataset follows UCI terms. If you later add institutional or patient data, obtain explicit permission and remove/aggregate identifiers; document consent and anonymization steps.

Quick setup

1. Create Python venv (Python >=3.8)

```bash
python -m venv .venv
source .venv/Scripts/activate     # on Windows (Git Bash: source .venv/Scripts/activate)
pip install -r requirements.txt
```

2. Download and prepare data

```bash
python src/download_prepare.py
```

3. Train model

```bash
python src/train.py
```

4. Run Streamlit app

```bash
streamlit run app.py
```

Repository contents

- `src/download_prepare.py` - downloads UCI processed files, merges, cleans, saves CSV
- `src/train.py` - trains LightGBM, saves model and SHAP summary plot to `models/`
- `app.py` - Streamlit UI for prediction and explanation
- `requirements.txt` - Python package dependencies

If you want me to also add a GitHub Actions workflow or Dockerfile, say so and I'll add it.