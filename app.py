# ============================================================
#  STEP 7 — Viva Demo App (Streamlit)
#  FILE: app.py
#  RUN:  streamlit run app.py
#  Make sure models.pkl is in the same folder first!
# ============================================================

import streamlit as st
import pickle
import pandas as pd

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="centered"
)

# ── Load saved models ─────────────────────────────────────────
@st.cache_resource
def load_models():
    with open('models.pkl', 'rb') as f:
        return pickle.load(f)

saved = load_models()
scaler = saved['scaler']
models = {
    'K-Nearest Neighbours (KNN)': saved['knn'],
    'Naive Bayes'                : saved['nb'],
    'Decision Tree'              : saved['dt'],
}

# ── Header ────────────────────────────────────────────────────
st.title("❤️ Heart Disease Risk Predictor")
st.markdown("**Cleveland Heart Disease Dataset — UCI ML Repository**")
st.markdown("Enter patient details below. The model will predict the risk of heart disease.")
st.divider()

# ── Sidebar: choose model ─────────────────────────────────────
st.sidebar.title("⚙️ Settings")
model_name = st.sidebar.selectbox("Choose Algorithm", list(models.keys()))
model      = models[model_name]
st.sidebar.info(f"Using: **{model_name}**")

# ── Input form ────────────────────────────────────────────────
st.subheader("Patient Information")

col1, col2 = st.columns(2)

with col1:
    age      = st.slider("Age (years)",              20, 80, 54)
    trestbps = st.slider("Resting Blood Pressure",   90, 200, 130)
    chol     = st.slider("Cholesterol (mg/dl)",      100, 400, 246)
    thalach  = st.slider("Max Heart Rate Achieved",  70, 210, 150)
    oldpeak  = st.slider("ST Depression (oldpeak)",  0.0, 6.0, 1.0, step=0.1)

with col2:
    sex      = st.selectbox("Sex",           ["Male", "Female"])
    cp       = st.selectbox("Chest Pain Type",
                            ["Typical Angina (0)",
                             "Atypical Angina (1)",
                             "Non-Anginal Pain (2)",
                             "Asymptomatic (3)"])
    fbs      = st.selectbox("Fasting Blood Sugar > 120?", ["No (0)", "Yes (1)"])
    restecg  = st.selectbox("Resting ECG",
                            ["Normal (0)", "ST-T Abnormality (1)", "LV Hypertrophy (2)"])
    exang    = st.selectbox("Exercise Induced Angina", ["No (0)", "Yes (1)"])
    slope    = st.selectbox("Slope of Peak ST",
                            ["Upsloping (0)", "Flat (1)", "Downsloping (2)"])
    ca       = st.selectbox("Major Vessels Coloured (0-3)", [0, 1, 2, 3])
    thal     = st.selectbox("Thalassemia",
                            ["Normal (3)", "Fixed Defect (6)", "Reversible Defect (7)"])

st.divider()

# ── Prediction ────────────────────────────────────────────────
if st.button("🔍 Predict Risk", use_container_width=True, type="primary"):

    # Convert inputs to numbers
    sex_val     = 1 if sex == "Male" else 0
    cp_val      = int(cp.split("(")[1].replace(")", ""))
    fbs_val     = int(fbs.split("(")[1].replace(")", ""))
    restecg_val = int(restecg.split("(")[1].replace(")", ""))
    exang_val   = int(exang.split("(")[1].replace(")", ""))
    slope_val   = int(slope.split("(")[1].replace(")", ""))
    thal_val    = int(thal.split("(")[1].replace(")", ""))

    # Build feature DataFrame (same column names as training data)
    features = pd.DataFrame([[age, sex_val, cp_val, trestbps, chol, fbs_val,
                               restecg_val, thalach, exang_val, oldpeak,
                               slope_val, ca, thal_val]],
                            columns=["age","sex","cp","trestbps","chol","fbs",
                                     "restecg","thalach","exang","oldpeak",
                                     "slope","ca","thal"])

    # Scale
    features_sc = scaler.transform(features)

    # Predict
    prediction = model.predict(features_sc)[0]
    probability = model.predict_proba(features_sc)[0]

    risk_pct = probability[1] * 100

    # ── Display result ────────────────────────────────────────
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(f"⚠️  HIGH RISK of Heart Disease")
    else:
        st.success(f"✅  LOW RISK of Heart Disease")

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Risk Score",     f"{risk_pct:.1f}%")
    col_b.metric("No Disease Prob", f"{probability[0]*100:.1f}%")
    col_c.metric("Disease Prob",    f"{probability[1]*100:.1f}%")

    # Risk bar
    st.progress(int(risk_pct))

    # Explanation
    st.markdown("---")
    st.caption(f"Algorithm used: **{model_name}**")
    if prediction == 1:
        st.caption("The model predicts signs consistent with heart disease. "
                   "This is a student project — consult a real doctor for medical advice.")
    else:
        st.caption("The model predicts no significant heart disease risk. "
                   "This is a student project — consult a real doctor for medical advice.")

# ── Footer ────────────────────────────────────────────────────
st.divider()
st.caption("Dataset: Cleveland Heart Disease | UCI ML Repository | "
           "Mini Project — KNN, Naive Bayes, Decision Tree")
