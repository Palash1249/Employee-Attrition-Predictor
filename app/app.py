import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(page_title="Attrition AI", page_icon="🏢",
                   layout="wide", initial_sidebar_state="expanded")

# ==================== CUSTOM CSS ====================
def load_css():
    st.markdown("""
    <style>
    /* ---- Global ---- */
    .stApp { background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%); }

    /* ---- Hide Streamlit defaults ---- */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    [data-testid="stSidebarNav"] { display: none; }   /* <-- HIDES DUPLICATE NAV */

    /* ---- Hero (emoji separate, only text gets gradient) ---- */
    .hero-text {
        background: linear-gradient(90deg, #6366f1, #8b5cf6, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 800;
        vertical-align: middle;
        margin-left: 0.5rem;
    }
    .subtitle {
        text-align: center; color: #94a3b8;
        font-size: 1.1rem; margin-bottom: 1.5rem;
    }

    h2, h3 { color: #e2e8f0 !important; }

    /* ---- Buttons ---- */
    .stButton > button {
        background: linear-gradient(90deg, #6366f1, #8b5cf6);
        color: white; border: none; border-radius: 12px;
        padding: 0.7rem 2rem; font-weight: 700; font-size: 1.1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4);
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(139, 92, 246, 0.6);
    }

    /* ---- Sidebar ---- */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e1b4b 0%, #312e81 100%);
    }
    [data-testid="stSidebar"] * { color: #e2e8f0; }

    /* ---- Sidebar page_link buttons styling ---- */
    [data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 12px;
        padding: 0.6rem 1rem;
        margin-bottom: 0.5rem;
        transition: all 0.3s ease;
    }
    [data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]:hover {
        background: linear-gradient(90deg, #6366f1, #8b5cf6);
        transform: translateX(4px);
    }

    label { color: #cbd5e1 !important; font-weight: 600 !important; }

    [data-testid="stMetric"] {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 16px; padding: 1rem;
    }
    </style>
    """, unsafe_allow_html=True)

load_css()

# ==================== SIDEBAR NAV ====================
with st.sidebar:
    st.markdown("## 🧭 Navigation")
    st.markdown("""
    <div style='background:rgba(99,102,241,0.2);padding:1rem;border-radius:12px;
    border-left:4px solid #8b5cf6;margin-bottom:1rem;'>
    <b>🏢 Attrition AI</b><br>
    <span style='color:#cbd5e1;font-size:0.9rem;'>HR Analytics & Prediction</span>
    </div>
    """, unsafe_allow_html=True)
    st.page_link("app.py", label="🔮  Prediction", use_container_width=True)
    st.page_link("pages/1_Analytics.py", label="📊  Analytics Dashboard", use_container_width=True)
    st.divider()
    st.markdown("<span style='color:#94a3b8;font-size:0.85rem;'>Built with ❤️ by Palash Halder using Streamlit & ML</span>",
                unsafe_allow_html=True)

# ==================== LOAD MODEL ====================
# Get the project ROOT (one level up from app/ folder)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(BASE_DIR, 'model', 'attrition_model.pkl'))
    scaler = joblib.load(os.path.join(BASE_DIR, 'model', 'scaler.pkl'))
    encoders = joblib.load(os.path.join(BASE_DIR, 'model', 'encoders.pkl'))
    feature_names = joblib.load(os.path.join(BASE_DIR, 'model', 'feature_names.pkl'))
    return model, scaler, encoders, feature_names

model, scaler, encoders, feature_names = load_artifacts()


# ==================== HERO ====================
st.markdown("""
<div style='text-align:center;padding:1rem 0 0.2rem 0;'>
    <span style='font-size:3rem;'>🏢</span>
    <span class="hero-text">Employee Attrition Predictor</span>
</div>
""", unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-powered insights to predict & prevent employee turnover</div>',
            unsafe_allow_html=True)

# ==================== INPUT FORM ====================
st.markdown("### 📋 Employee Profile")
col1, col2, col3 = st.columns(3)

with col1:
    Age = st.slider("Age", 18, 60, 30)
    MonthlyIncome = st.number_input("Monthly Income ($)", 1000, 20000, 5000)
    OverTime = st.selectbox("OverTime", ["Yes", "No"])
    JobSatisfaction = st.select_slider("Job Satisfaction", [1, 2, 3, 4], value=3)
    WorkLifeBalance = st.select_slider("Work-Life Balance", [1, 2, 3, 4], value=3)
    DistanceFromHome = st.slider("Distance From Home (km)", 1, 30, 5)

with col2:
    TotalWorkingYears = st.slider("Total Working Years", 0, 40, 10)
    YearsAtCompany = st.slider("Years At Company", 0, 40, 5)
    YearsInCurrentRole = st.slider("Years In Current Role", 0, 20, 3)
    YearsSinceLastPromotion = st.slider("Years Since Last Promotion", 0, 15, 1)
    NumCompaniesWorked = st.slider("Num Companies Worked", 0, 10, 2)
    PercentSalaryHike = st.slider("Percent Salary Hike (%)", 10, 25, 15)

with col3:
    JobRole = st.selectbox("Job Role", list(encoders['JobRole'].classes_))
    Department = st.selectbox("Department", list(encoders['Department'].classes_))
    MaritalStatus = st.selectbox("Marital Status", list(encoders['MaritalStatus'].classes_))
    BusinessTravel = st.selectbox("Business Travel", list(encoders['BusinessTravel'].classes_))
    EducationField = st.selectbox("Education Field", list(encoders['EducationField'].classes_))
    Gender = st.selectbox("Gender", list(encoders['Gender'].classes_))

st.write("")
predict = st.button("🔮  Predict Attrition Risk", type="primary", use_container_width=True)

if predict:
    input_dict = {
        'Age': Age, 'BusinessTravel': BusinessTravel, 'DailyRate': 800,
        'Department': Department, 'DistanceFromHome': DistanceFromHome, 'Education': 3,
        'EducationField': EducationField, 'EnvironmentSatisfaction': 3, 'Gender': Gender,
        'HourlyRate': 65, 'JobInvolvement': 3, 'JobLevel': 2, 'JobRole': JobRole,
        'JobSatisfaction': JobSatisfaction, 'MaritalStatus': MaritalStatus,
        'MonthlyIncome': MonthlyIncome, 'MonthlyRate': 14000,
        'NumCompaniesWorked': NumCompaniesWorked, 'OverTime': OverTime,
        'PercentSalaryHike': PercentSalaryHike, 'PerformanceRating': 3,
        'RelationshipSatisfaction': 3, 'StockOptionLevel': 1,
        'TotalWorkingYears': TotalWorkingYears, 'TrainingTimesLastYear': 3,
        'WorkLifeBalance': WorkLifeBalance, 'YearsAtCompany': YearsAtCompany,
        'YearsInCurrentRole': YearsInCurrentRole,
        'YearsSinceLastPromotion': YearsSinceLastPromotion, 'YearsWithCurrManager': 3
    }
    input_df = pd.DataFrame([input_dict])
    for col, le in encoders.items():
        input_df[col] = le.transform(input_df[col].astype(str))
    input_df = input_df[feature_names]
    input_scaled = scaler.transform(input_df)
    pred = model.predict(input_scaled)[0]
    proba = model.predict_proba(input_scaled)[0][1]

    st.write("")
    if pred == 1:
        st.markdown(f"""
        <div style='background:linear-gradient(90deg,#ef4444,#dc2626);padding:2rem;
        border-radius:18px;text-align:center;box-shadow:0 8px 30px rgba(239,68,68,0.4);'>
        <h1 style='color:white;margin:0;'>⚠️ HIGH ATTRITION RISK</h1>
        <h2 style='color:white;margin:0.5rem 0 0 0;'>Probability: {proba*100:.1f}%</h2>
        <p style='color:#fee2e2;margin-top:0.5rem;'>This employee is likely to leave. Immediate action recommended.</p>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div style='background:linear-gradient(90deg,#10b981,#059669);padding:2rem;
        border-radius:18px;text-align:center;box-shadow:0 8px 30px rgba(16,185,129,0.4);'>
        <h1 style='color:white;margin:0;'>✅ LIKELY TO STAY</h1>
        <h2 style='color:white;margin:0.5rem 0 0 0;'>Attrition Probability: {proba*100:.1f}%</h2>
        <p style='color:#d1fae5;margin-top:0.5rem;'>This employee appears engaged and stable.</p>
        </div>""", unsafe_allow_html=True)

    st.write("")
    st.progress(float(proba))