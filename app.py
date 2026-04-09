# ==========================================
# HEART FAILURE RISK DASHBOARD (FINAL)
# ==========================================

import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(page_title="Heart Risk AI", layout="wide")

# -------------------------------
# LOAD MODEL
# -------------------------------
@st.cache_resource
def load_model():
    df = pd.read_csv("data/heart_failure_clinical_records_dataset.csv")

    X = df.drop("DEATH_EVENT", axis=1)
    y = df["DEATH_EVENT"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_res)

    model = XGBClassifier(
        n_estimators=500,
        learning_rate=0.03,
        max_depth=5,
        subsample=0.9,
        colsample_bytree=0.9,
        gamma=0.1,
        scale_pos_weight=2,
        random_state=42,
        eval_metric='logloss'
    )

    model.fit(X_train_scaled, y_train_res)

    return model, scaler, X.columns


model, scaler, feature_names = load_model()

# -------------------------------
# HEADER
# -------------------------------
st.title("❤️ Heart Failure Risk Dashboard")
st.markdown("### AI-powered patient survival prediction")

# -------------------------------
# LAYOUT
# -------------------------------
col1, col2 = st.columns(2)

# LEFT INPUTS
with col1:
    st.subheader("🧾 Patient Details")

    age = st.slider("Age", 20, 100, 50)
    anaemia = st.selectbox("Anaemia", [0, 1])
    diabetes = st.selectbox("Diabetes", [0, 1])
    high_blood_pressure = st.selectbox("High BP", [0, 1])
    smoking = st.selectbox("Smoking", [0, 1])
    sex = st.selectbox("Sex (0=F,1=M)", [0, 1])

# RIGHT INPUTS
with col2:
    st.subheader("🧪 Clinical Data")

    ejection_fraction = st.slider("Ejection Fraction", 10, 80, 30)
    serum_creatinine = st.number_input("Serum Creatinine", 0.5, 10.0, 1.0)
    serum_sodium = st.slider("Serum Sodium", 110, 150, 135)
    platelets = st.number_input("Platelets", 100000, 850000, 250000)
    creatinine_phosphokinase = st.number_input("CPK", 20, 8000, 200)
    time = st.slider("Follow-up Time", 1, 300, 100)

# -------------------------------
# CREATE INPUT DATA
# -------------------------------
input_data = pd.DataFrame([[
    age, anaemia, creatinine_phosphokinase, diabetes,
    ejection_fraction, high_blood_pressure, platelets,
    serum_creatinine, serum_sodium, sex, smoking, time
]], columns=feature_names)

input_scaled = scaler.transform(input_data)

# -------------------------------
# PREDICTION
# -------------------------------
if st.button("🔍 Predict Risk"):

    prob = model.predict_proba(input_scaled)[0][1]

    st.subheader("📊 Risk Analysis")

    # Progress bar
    st.progress(float(prob))

    st.write(f"### Risk Score: {prob:.2f}")

    # Risk levels
    if prob > 0.4:
        st.error("⚠️ High Risk of Death")
    elif prob > 0.25:
        st.warning("⚠️ Moderate Risk")
    else:
        st.success("✅ Low Risk (Survival Likely)")

    # -------------------------------
    # INSIGHTS (FIXED)
    # -------------------------------
    st.markdown("### 🧠 Insights")

    insights = []

    if ejection_fraction < 25:
        insights.append("Low ejection fraction increases risk")

    if serum_creatinine > 2:
        insights.append("High creatinine indicates kidney stress")

    if age > 70:
        insights.append("Advanced age increases mortality risk")

    if diabetes == 1:
        insights.append("Diabetes contributes to cardiovascular risk")

    if smoking == 1:
        insights.append("Smoking increases heart failure risk")

    # Show insights
    if insights:
        for item in insights:
            st.write(f"• {item}")
    else:
        st.success("No major risk factors detected for given inputs")