import os
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(
    page_title="NovaCredit AI | Smart Loan & Risk Engine",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# High-Impact FinTech Command Center CSS (Single Screen, Glowing Aurora Dark Theme)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    .stApp {
        background:
            radial-gradient(circle at 12% 10%, rgba(99, 102, 241, 0.35) 0%, transparent 40%),
            radial-gradient(circle at 88% 18%, rgba(16, 185, 129, 0.25) 0%, transparent 42%),
            radial-gradient(circle at 50% 90%, rgba(14, 165, 233, 0.25) 0%, transparent 45%),
            linear-gradient(160deg, #050814 0%, #0b1124 50%, #060a17 100%);
        color: #f8fafc;
    }
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 1.5rem !important;
        max-width: 1360px;
    }
    .hero-shell {
        background: linear-gradient(125deg, rgba(30, 41, 59, 0.72) 0%, rgba(15, 23, 42, 0.85) 100%);
        border: 1px solid rgba(99, 102, 241, 0.45);
        box-shadow: 0 0 35px rgba(99, 102, 241, 0.2), inset 0 1px 0 rgba(255, 255, 255, 0.12);
        border-radius: 20px;
        padding: 20px 28px;
        margin-bottom: 20px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
    }
    .pill-tag {
        display: inline-block;
        background: linear-gradient(90deg, #6366f1, #06b6d4);
        color: #ffffff;
        font-size: 0.72rem;
        font-weight: 800;
        padding: 4px 12px;
        border-radius: 999px;
        letter-spacing: 1.1px;
        text-transform: uppercase;
        margin-bottom: 6px;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #ffffff 0%, #7dd3fc 55%, #34d399 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        line-height: 1.15;
    }
    .hero-sub {
        color: #94a3b8;
        font-size: 0.92rem;
        margin-top: 4px;
    }
    .live-pill {
        background: rgba(16, 185, 129, 0.15);
        border: 1px solid rgba(16, 185, 129, 0.5);
        color: #34d399;
        padding: 8px 16px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.5px;
    }
    .panel-header {
        font-size: 1.05rem;
        font-weight: 700;
        color: #e2e8f0;
        letter-spacing: 0.3px;
        margin-bottom: 12px;
        padding-bottom: 8px;
        border-bottom: 1px solid rgba(148, 163, 184, 0.16);
    }
    .kpi-tile {
        background: linear-gradient(145deg, rgba(30, 41, 59, 0.8), rgba(15, 23, 42, 0.92));
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 16px;
        padding: 14px 12px;
        text-align: center;
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.3);
    }
    .kpi-lbl {
        font-size: 0.72rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        font-weight: 700;
    }
    .kpi-num-1 { font-size: 1.45rem; font-weight: 800; color: #38bdf8; margin-top: 4px; }
    .kpi-num-2 { font-size: 1.45rem; font-weight: 800; color: #c084fc; margin-top: 4px; }
    .kpi-num-3 { font-size: 1.45rem; font-weight: 800; color: #34d399; margin-top: 4px; }
    .verdict-pass {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.24), rgba(6, 182, 212, 0.16));
        border: 1.5px solid #10b981;
        box-shadow: 0 0 25px rgba(16, 185, 129, 0.22);
        border-radius: 16px;
        padding: 18px 22px;
        margin-top: 8px;
    }
    .verdict-fail {
        background: linear-gradient(135deg, rgba(244, 63, 94, 0.24), rgba(249, 115, 22, 0.16));
        border: 1.5px solid #f43f5e;
        box-shadow: 0 0 25px rgba(244, 63, 94, 0.22);
        border-radius: 16px;
        padding: 18px 22px;
        margin-top: 8px;
    }
    div.stButton > button {
        background: linear-gradient(90deg, #6366f1 0%, #0ea5e9 50%, #10b981 100%) !important;
        color: #ffffff !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.65rem 1.2rem !important;
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.4) !important;
        transition: all 0.2s ease !important;
    }
    div.stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 10px 26px rgba(16, 185, 129, 0.45) !important;
    }header[data-testid="stHeader"] {display: none !important;}
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_or_train_engine():
    os.makedirs('data', exist_ok=True)
    os.makedirs('models', exist_ok=True)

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

    df_model = df.copy()
    df_model['Emp_Code'] = df_model['Employment_Type'].map({'Salaried': 1, 'Self-Employed': 0})
    X = df_model[['Monthly_Income', 'Loan_Amount', 'Credit_Score', 'Existing_Loans', 'Emp_Code']]
    y = df_model['Loan_Approved']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)
    joblib.dump({'model': rf_model}, 'models/loan_model.pkl')
    return rf_model

model = load_or_train_engine()

# Top Command-Center Banner (Single View, Zero Clutter)
st.markdown("""
<div class="hero-shell">
    <div>
        <div class="pill-tag">NovaCredit AI • Retail Banking Suite</div>
        <div class="hero-title">Smart Loan Eligibility & Credit Risk Engine</div>
        <div class="hero-sub">Instant AI Underwriting, Repayment Capacity & EMI Risk Assessment for Customers & Bank Managers</div>
    </div>
    <div class="live-pill">● REAL-TIME AI UNDERWRITING ACTIVE</div>
</div>
""", unsafe_allow_html=True)

# Single-Screen 3-Column Enterprise Layout
col_input, col_center, col_chart = st.columns([1.05, 1.1, 1.05], gap="large")

with col_input:
    st.markdown('<div class="panel-header">💳 Applicant Financial Profile</div>', unsafe_allow_html=True)
    income = st.slider("Monthly Net Income (₹)", 20000, 150000, 85000, step=5000)
    loan_amt = st.slider("Requested Loan Amount (₹)", 50000, 1000000, 350000, step=25000)
    cibil = st.slider("CIBIL Credit Score", 500, 850, 760)

    c1, c2 = st.columns(2)
    with c1:
        tenure_years = st.selectbox("Tenure (Years)", [1, 2, 3, 4, 5, 7], index=2)
    with c2:
        existing = st.selectbox("Active Loans", [0, 1, 2, 3])

    emp = st.radio("Employment Profile", ["Salaried", "Self-Employed"], horizontal=True)
    emp_code = 1 if emp == "Salaried" else 0

    # EMI & Repayment Calculations (10.5% p.a.)
    r = 0.105 / 12
    n_months = tenure_years * 12
    emi = int((loan_amt * r * ((1 + r) ** n_months)) / (((1 + r) ** n_months) - 1))
    emi_ratio = round((emi / income) * 100, 1)

    input_df = pd.DataFrame(
        [[income, loan_amt, cibil, existing, emp_code]],
        columns=['Monthly_Income', 'Loan_Amount', 'Credit_Score', 'Existing_Loans', 'Emp_Code']
    )
    pred = model.predict(input_df)[0]
    prob = round(model.predict_proba(input_df)[0][1] * 100, 1)

    st.markdown("<br>", unsafe_allow_html=True)
    st.button("⚡ Run Instant Credit Assessment", use_container_width=True)

with col_center:
    st.markdown('<div class="panel-header">🎯 Live AI Risk & Approval Verdict</div>', unsafe_allow_html=True)

    # 3 Neon KPI Tiles
    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(f'<div class="kpi-tile"><div class="kpi-lbl">Monthly EMI</div><div class="kpi-num-1">₹{emi:,}</div></div>', unsafe_allow_html=True)
    with k2:
        st.markdown(f'<div class="kpi-tile"><div class="kpi-lbl">EMI Burden</div><div class="kpi-num-2">{emi_ratio}%</div></div>', unsafe_allow_html=True)
    with k3:
        tier = "LOW RISK" if prob >= 70 else ("MODERATE" if prob >= 45 else "HIGH RISK")
        st.markdown(f'<div class="kpi-tile"><div class="kpi-lbl">Risk Grade</div><div class="kpi-num-3">{tier}</div></div>', unsafe_allow_html=True)

    # Interactive Animated Gauge Meter
    gauge_fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob,
        number={'suffix': "%", 'font': {'size': 42, 'color': '#ffffff', 'family': 'Plus Jakarta Sans'}},
        title={'text': "Approval Confidence Index", 'font': {'size': 14, 'color': '#94a3b8'}},
        gauge={
            'axis': {'range': [0, 100], 'tickcolor': '#64748b'},
            'bar': {'color': '#10b981' if pred == 1 else '#f43f5e', 'thickness': 0.3},
            'bgcolor': 'rgba(15, 23, 42, 0.7)',
            'borderwidth': 1,
            'bordercolor': 'rgba(148, 163, 184, 0.25)',
            'steps': [
                {'range': [0, 45], 'color': 'rgba(244, 63, 94, 0.22)'},
                {'range': [45, 70], 'color': 'rgba(245, 158, 11, 0.22)'},
                {'range': [70, 100], 'color': 'rgba(16, 185, 129, 0.22)'}
            ],
            'threshold': {'line': {'color': '#38bdf8', 'width': 3}, 'thickness': 0.8, 'value': 50}
        }
    ))
    gauge_fig.update_layout(
        height=235,
        margin=dict(l=15, r=15, t=35, b=5),
        paper_bgcolor='rgba(0,0,0,0)',
        font={'family': 'Plus Jakarta Sans'}
    )
    st.plotly_chart(gauge_fig, use_container_width=True)

    # Glowing Verdict Card
    if pred == 1:
        st.markdown(f"""
        <div class="verdict-pass">
            <div style="font-size:1.1rem; font-weight:800; color:#34d399;">✅ SANCTION APPROVED ({prob}% Confidence)</div>
            <div style="font-size:0.88rem; color:#e2e8f0; margin-top:5px;">
                Meets CIBIL & repayment criteria. Approved for <b>₹{loan_amt:,}</b> ({tenure_years} yrs @ 10.5% p.a. | EMI <b>₹{emi:,}/mo</b>).
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="verdict-fail">
            <div style="font-size:1.1rem; font-weight:800; color:#fb7185;">⚠️ HIGH RISK — DECLINED ({prob}% Confidence)</div>
            <div style="font-size:0.88rem; color:#ffe4e6; margin-top:5px;">
                Below automated sanction threshold. Improve CIBIL score (≥ 680), reduce requested loan amount, or close active loans.
            </div>
        </div>
        """, unsafe_allow_html=True)

with col_chart:
    st.markdown('<div class="panel-header">📊 Eligibility & Repayment Analytics</div>', unsafe_allow_html=True)

    # Interactive Benchmark Comparison Chart (Updates dynamically with every slider)
    cibil_strength = min(round((cibil / 680) * 100, 1), 135)
    income_capacity = min(round(((income * 12) / (loan_amt * 0.4)) * 100, 1), 135)
    repayment_safety = min(round((45 / max(emi_ratio, 1)) * 100, 1), 135)

    categories = ["CIBIL Score", "Income Power", "EMI Safety", "AI Score"]
    applicant_vals = [cibil_strength, income_capacity, repayment_safety, prob]
    benchmark_vals = [100, 100, 100, 50]

    bar_fig = go.Figure()
    bar_fig.add_trace(go.Bar(
        name="Applicant Score",
        x=categories,
        y=applicant_vals,
        marker=dict(
            color=['#6366f1', '#06b6d4', '#10b981', '#a855f7'],
            line=dict(color='rgba(255,255,255,0.3)', width=1)
        ),
        text=[f"{v}%" for v in applicant_vals],
        textposition="outside",
        textfont=dict(color="#f8fafc", size=11)
    ))
    bar_fig.add_trace(go.Scatter(
        name="Bank Minimum",
        x=categories,
        y=benchmark_vals,
        mode="lines+markers",
        line=dict(color="#f59e0b", width=3, dash="dash"),
        marker=dict(size=8, color="#f59e0b")
    ))
    bar_fig.update_layout(
        height=395,
        margin=dict(l=10, r=10, t=25, b=10),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(15, 23, 42, 0.45)',
        font=dict(color='#cbd5e1', family='Plus Jakarta Sans'),
        yaxis=dict(range=[0, 155], gridcolor='rgba(148,163,184,0.12)', title="Score (%)"),
        xaxis=dict(gridcolor='rgba(148,163,184,0.08)'),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(bar_fig, use_container_width=True)
