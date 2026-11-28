import streamlit as st
import pandas as pd
import joblib

saved = joblib.load('models/loan_model.pkl')
model = saved['model']
lr_acc = saved['lr_acc']
dt_acc = saved['dt_acc']
rf_acc = saved['rf_acc']

df = pd.read_csv('data/loan_applications.csv')

st.set_page_config(page_title="Smart Loan Approval Predictor", layout="wide")
st.title("Smart Loan Approval & Risk Prediction System")
st.caption("Siemens Data Science Master Virtual Internship Review | B.Tech CSE (AIML)")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Dataset Records", f"{len(df)} Applicants")
c2.metric("Logistic Regression", f"{lr_acc}%")
c3.metric("Decision Tree", f"{dt_acc}%")
c4.metric("Random Forest (Best)", f"{rf_acc}%", delta="Selected Model")

st.divider()

left, right = st.columns(2)

with left:
    st.subheader("Enter Applicant Details")
    income = st.slider("Monthly Income (₹)", 20000, 150000, 65000, step=5000)
    loan_amt = st.slider("Requested Loan Amount (₹)", 50000, 1000000, 300000, step=25000)
    cibil = st.slider("Credit / CIBIL Score", 500, 850, 740)
    existing = st.selectbox("Existing Active Loans", [0, 1, 2, 3])
    emp = st.radio("Employment Type", ["Salaried", "Self-Employed"], horizontal=True)

    emp_code = 1 if emp == "Salaried" else 0

    input_df = pd.DataFrame(
        [[income, loan_amt, cibil, existing, emp_code]],
        columns=['Monthly_Income', 'Loan_Amount', 'Credit_Score', 'Existing_Loans', 'Emp_Code']
    )
    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1] * 100

    if st.button("Predict Loan Eligibility", type="primary"):
        if pred == 1:
            st.success(f"APPROVED — Approval Confidence: {prob:.1f}%")
            st.info("Status: Low Risk. Applicant meets income and CIBIL credit criteria.")
        else:
            st.error(f"REJECTED — Approval Confidence: {prob:.1f}% (High Risk)")
            st.warning("Suggestion: Requires CIBIL score 680+, lower loan amount, or fewer active loans.")

with right:
    st.subheader("Live Applicant Risk & Eligibility Chart")
    
    # Dynamic chart that updates immediately whenever you move any slider
    required_annual_income = loan_amt * 0.4
    actual_annual_income = income * 12

    chart_df = pd.DataFrame({
        "Applicant Score (%)": [
            min(round((cibil / 680) * 100, 1), 130),
            min(round((actual_annual_income / required_annual_income) * 100, 1), 130),
            round(prob, 1)
        ],
        "Minimum Required (%)": [100, 100, 50]
    }, index=["CIBIL Credit Strength", "Income-to-Loan Capacity", "AI Approval Probability"])

    st.bar_chart(chart_df)
    st.caption("Bars above 100% meet bank eligibility benchmarks; bars below 100% indicate risk.")

st.divider()

with st.expander("View Model Feature Importance, Accuracy Comparison & Dataset"):
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.image("feature_importance.png", use_container_width=True)
    with col_b:
        st.image("model_comparison.png", use_container_width=True)
    with col_c:
        st.dataframe(df.head(10), use_container_width=True)