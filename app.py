import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

@st.cache_resource
def load_or_train_pipeline():
    os.makedirs('data', exist_ok=True)
    os.makedirs('models', exist_ok=True)

    # 1. Generate & clean dataset if not present
    if not os.path.exists('data/loan_applications.csv'):
        np.random.seed(42)
        n = 1000
        income = np.random.randint(20000, 150000, n)
        loan_amount = np.random.randint(50000, 1000000, n)
        credit_score = np.random.randint(500, 850, n)
        existing_loans = np.random.randint(0, 4, n)
        emp_type = np.random.choice(['Salaried', 'Self-Employed'], n)

        approved = np.where(
            (credit_score >= 680) & (income * 12 >= loan_amount * 0.4) & (existing_loans <= 2),
            1, 0
        )
        flip_indices = np.random.choice(n, size=int(0.05 * n), replace=False)
        approved[flip_indices] = 1 - approved[flip_indices]

        df = pd.DataFrame({
            'Monthly_Income': income,
            'Loan_Amount': loan_amount,
            'Credit_Score': credit_score,
            'Existing_Loans': existing_loans,
            'Employment_Type': emp_type,
            'Loan_Approved': approved
        })
        df.drop_duplicates(inplace=True)
        df.to_csv('data/loan_applications.csv', index=False)
    else:
        df = pd.read_csv('data/loan_applications.csv')

    # 2. Train & compare models
    df_model = df.copy()
    df_model['Emp_Code'] = df_model['Employment_Type'].map({'Salaried': 1, 'Self-Employed': 0})
    X = df_model[['Monthly_Income', 'Loan_Amount', 'Credit_Score', 'Existing_Loans', 'Emp_Code']]
    y = df_model['Loan_Approved']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    lr_model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
    lr_acc = round(accuracy_score(y_test, lr_model.predict(X_test)) * 100, 1)

    dt_model = DecisionTreeClassifier(max_depth=5, random_state=42).fit(X_train, y_train)
    dt_acc = round(accuracy_score(y_test, dt_model.predict(X_test)) * 100, 1)

    rf_model = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)
    rf_acc = round(accuracy_score(y_test, rf_model.predict(X_test)) * 100, 1)

    saved = {'model': rf_model, 'lr_acc': lr_acc, 'dt_acc': dt_acc, 'rf_acc': rf_acc}
    joblib.dump(saved, 'models/loan_model.pkl')

    # 3. Generate report charts if missing
    if not os.path.exists('feature_importance.png'):
        features = ['Monthly Income', 'Loan Amount', 'Credit Score', 'Existing Loans', 'Employment Type']
        plt.figure(figsize=(7, 4))
        plt.barh(features, rf_model.feature_importances_, color='#1b5e20')
        plt.xlabel('Importance Score')
        plt.title('Key Factors Influencing Loan Approval')
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=150)
        plt.close()

    if not os.path.exists('model_comparison.png'):
        algos = ['Logistic Regression', 'Decision Tree', 'Random Forest']
        scores = [lr_acc, dt_acc, rf_acc]
        plt.figure(figsize=(6, 4))
        plt.bar(algos, scores, color=['#78909c', '#0288d1', '#2e7d32'])
        plt.ylim(0, 105)
        plt.ylabel('Accuracy (%)')
        plt.title('Model Accuracy Comparison')
        for i, v in enumerate(scores):
            plt.text(i, v + 1.5, f"{v}%", ha='center', fontweight='bold')
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=150)
        plt.close()

    return df, saved

df, saved = load_or_train_pipeline()
model = saved['model']
lr_acc = saved['lr_acc']
dt_acc = saved['dt_acc']
rf_acc = saved['rf_acc']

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
