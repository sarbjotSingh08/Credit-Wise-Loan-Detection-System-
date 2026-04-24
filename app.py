import streamlit as st
import pandas as pd
import joblib

# ==============================
# LOAD MODEL FILES
# ==============================
model = joblib.load("model/loan_model.pkl")
scaler = joblib.load("model/scaler.pkl")
columns = joblib.load("model/columns.pkl")

st.markdown("""
<style>

/* ===== GLOBAL (WHITE BACKGROUND) ===== */
html, body, [class*="css"] {
    background-color: #ffffff !important;
    color: #111827 !important;  /* dark text */
}

.block-container {
    padding-top: 1rem;
}

/* ===== TITLE ===== */
.title {
    font-size: 34px;
    font-weight: 800;
    text-align: center;
    background: linear-gradient(90deg, #2563eb, #4f46e5);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 15px;
}

/* ===== CARDS ===== */
.card {
    background: #f9fafb;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
    box-shadow: 0 4px 12px rgba(0,0,0,0.08);
    margin-bottom: 15px;
}

/* ===== SUBHEADINGS ===== */
h3 {
    color: #2563eb !important;
}

/* ===== INPUT FIELDS ===== */
input, select {
    background-color: #eef2ff !important;  /* light blue */
    color: #111827 !important;
    border: 1px solid #c7d2fe !important;
    border-radius: 8px !important;
    padding: 6px;
}

/* Focus effect */
input:focus, select:focus {
    border: 1px solid #2563eb !important;
    box-shadow: 0 0 6px rgba(37, 99, 235, 0.4);
}

/* ===== SLIDER ===== */
.stSlider > div {
    color: #2563eb;
}

/* ===== BUTTONS ===== */
.stButton>button {
    border-radius: 10px;
    height: 45px;
    font-weight: 600;
    border: none;
    transition: 0.25s ease;
}

/* Hover */
.stButton>button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 12px rgba(0,0,0,0.15);
}

/* Predict button (main CTA) */
.stButton:last-child button {
    background: linear-gradient(90deg, #2563eb, #4f46e5);
    color: white;
}

/* ===== DIVIDER ===== */
hr {
    border: 1px solid #e5e7eb;
}

</style>
""", unsafe_allow_html=True)
st.set_page_config(page_title="Loan Approval System", layout="centered")
st.title("🏦 CreditWise Loan Approval System")

# ==============================
# TEST CASE BUTTONS
# ==============================
col1, col2, col3 = st.columns(3)

# Approved
with col1:
    if st.button("✅ Approved Test"):
        st.session_state.update({
            "Applicant_Income": 80000,
            "Coapplicant_Income": 20000,
            "Age": 35,
            "Dependents": 1,
            "Credit_Score": 780,
            "Existing_Loans": 0,
            "DTI_Ratio": 0.2,
            "Savings": 200000,
            "Collateral_Value": 500000,
            "Loan_Amount": 200000,
            "Loan_Term": 60
        })

# Rejected
with col2:
    if st.button("❌ Rejected Test"):
        st.session_state.update({
            "Applicant_Income": 10000,
            "Coapplicant_Income": 0,
            "Age": 28,
            "Dependents": 3,
            "Credit_Score": 580,
            "Existing_Loans": 3,
            "DTI_Ratio": 0.6,
            "Savings": 5000,
            "Collateral_Value": 10000,
            "Loan_Amount": 200000,
            "Loan_Term": 36
        })

# Review
with col3:
    if st.button("⚠️ Review Test"):
        st.session_state.update({
            "Applicant_Income": 60000,
            "Coapplicant_Income": 15000,
            "Age": 34,
            "Dependents": 1,
            "Credit_Score": 700,
            "Existing_Loans": 1,
            "DTI_Ratio": 0.30,
            "Savings": 80000,
            "Collateral_Value": 250000,
            "Loan_Amount": 200000,
            "Loan_Term": 60
        })

st.divider()

# ==============================
# INPUTS
# ==============================
Applicant_Income = st.number_input("Applicant Income", key="Applicant_Income")
Coapplicant_Income = st.number_input("Coapplicant Income", key="Coapplicant_Income")
Age = st.number_input("Age", 18, 100, key="Age")
Dependents = st.number_input("Dependents", key="Dependents")
Credit_Score = st.number_input("Credit Score", 300, 900, key="Credit_Score")
Existing_Loans = st.number_input("Existing Loans", key="Existing_Loans")
DTI_Ratio = st.slider("DTI Ratio", 0.0, 1.0, key="DTI_Ratio")
Savings = st.number_input("Savings", key="Savings")
Collateral_Value = st.number_input("Collateral Value", key="Collateral_Value")
Loan_Amount = st.number_input("Loan Amount", key="Loan_Amount")
Loan_Term = st.number_input("Loan Term", key="Loan_Term")

Education_Level = st.selectbox("Education Level", [0, 1])
Employer_Category = st.selectbox("Employer Category", [0,1,2,3,4])

# ==============================
# ENCODING
# ==============================
employment = st.selectbox("Employment", ["Salaried","Self-employed","Unemployed"])
emp_s = 1 if employment=="Salaried" else 0
emp_se = 1 if employment=="Self-employed" else 0
emp_u = 1 if employment=="Unemployed" else 0

marital = st.selectbox("Marital Status", ["Single","Married"])
marital_single = 1 if marital=="Single" else 0

purpose = st.selectbox("Loan Purpose", ["Car","Education","Home","Personal"])
p_car = 1 if purpose=="Car" else 0
p_edu = 1 if purpose=="Education" else 0
p_home = 1 if purpose=="Home" else 0
p_personal = 1 if purpose=="Personal" else 0

area = st.selectbox("Property Area", ["Rural","Semiurban","Urban"])
area_semi = 1 if area=="Semiurban" else 0
area_urban = 1 if area=="Urban" else 0

gender = st.selectbox("Gender", ["Male","Female"])
male = 1 if gender=="Male" else 0

# ==============================
# FEATURE ENGINEERING
# ==============================
DTI_Ratio_sq = DTI_Ratio ** 2
Credit_Score_sq = Credit_Score ** 2

# ==============================
# PREDICTION
# ==============================
if st.button("Predict Loan Status"):

    data = {
        "Applicant_Income": Applicant_Income,
        "Coapplicant_Income": Coapplicant_Income,
        "Age": Age,
        "Dependents": Dependents,
        "Credit_Score": Credit_Score,
        "Existing_Loans": Existing_Loans,
        "DTI_Ratio": DTI_Ratio,
        "Savings": Savings,
        "Collateral_Value": Collateral_Value,
        "Loan_Amount": Loan_Amount,
        "Loan_Term": Loan_Term,
        "Education_Level": Education_Level,
        "Employer_Category": Employer_Category,
        "Employment_Status_Salaried": emp_s,
        "Employment_Status_Self-employed": emp_se,
        "Employment_Status_Unemployed": emp_u,
        "Marital_Status_Single": marital_single,
        "Loan_Purpose_Car": p_car,
        "Loan_Purpose_Education": p_edu,
        "Loan_Purpose_Home": p_home,
        "Loan_Purpose_Personal": p_personal,
        "Property_Area_Semiurban": area_semi,
        "Property_Area_Urban": area_urban,
        "Gender_Male": male,
        "DTI_Ratio_sq": DTI_Ratio_sq,
        "Credit_Score_sq": Credit_Score_sq
    }

    df = pd.DataFrame([data])
    df = df[columns]
    df_scaled = scaler.transform(df)

    proba = model.predict_proba(df_scaled)[0][1]

    # ==============================
    # DECISION LOGIC
    # ==============================
    if proba >= 0.70:
        decision = "Approved"
        st.success("✅ Loan Approved")
    elif proba >= 0.50:
        decision = "Review"
        st.warning("⚠️ Needs Manual Review")
    else:
        decision = "Rejected"
        st.error("❌ Loan Rejected")

    # Confidence
    confidence = max(proba, 0.15)
    st.write(f"Confidence: {confidence*100:.2f}%")

    # ==============================
    # SUGGESTIONS + ACTIONS
    # ==============================
    st.subheader("📌 Suggestions & Actions")

    if decision != "Approved":

        if Credit_Score < 650:
            st.write("🔹 Improve Credit Score")
            st.caption("👉 Pay EMIs on time, clear dues, avoid late payments")

        if DTI_Ratio > 0.4:
            st.write("🔹 Reduce DTI Ratio")
            st.caption("👉 Reduce debts or increase income")

        if Existing_Loans > 2:
            st.write("🔹 Reduce Existing Loans")
            st.caption("👉 Close smaller loans before applying")

        if Applicant_Income < 20000:
            st.write("🔹 Increase Income")
            st.caption("👉 Add co-applicant or extra income source")

        if Savings < 50000:
            st.write("🔹 Increase Savings")
            st.caption("👉 Maintain higher bank balance")

        if Collateral_Value < Loan_Amount:
            st.write("🔹 Improve Collateral")
            st.caption("👉 Provide higher value assets")

    else:
        st.success("🎉 Strong profile — No improvements needed")