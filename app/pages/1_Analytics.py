import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

st.set_page_config(page_title="Analytics", page_icon="📊", layout="wide")

# ---- Dark theme for matplotlib ----
plt.style.use('dark_background')
PURPLE, CORAL, GREEN = '#8b5cf6', '#ef4444', '#10b981'

st.markdown("""
<style>
.stApp { background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%); }
#MainMenu {visibility: hidden;} footer {visibility: hidden;} header {visibility: hidden;}
[data-testid="stSidebarNav"] { display: none; }   /* HIDE DUPLICATE NAV */
.hero-text { background: linear-gradient(90deg,#6366f1,#8b5cf6,#ec4899);
-webkit-background-clip: text; -webkit-text-fill-color: transparent;
font-size: 2.4rem; font-weight: 800; vertical-align: middle; margin-left:0.5rem;}
h2,h3 { color:#e2e8f0 !important; }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#1e1b4b,#312e81); }
[data-testid="stSidebar"] * { color:#e2e8f0; }
[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] {
background: rgba(255,255,255,0.05); border:1px solid rgba(255,255,255,0.1);
border-radius:12px; padding:0.6rem 1rem; margin-bottom:0.5rem; transition:all 0.3s ease;}
[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]:hover {
background: linear-gradient(90deg,#6366f1,#8b5cf6); transform:translateX(4px);}
[data-testid="stMetric"] { background: rgba(255,255,255,0.05);
border:1px solid rgba(255,255,255,0.1); border-radius:16px; padding:1rem; }
label { color:#cbd5e1 !important; font-weight:600 !important; }
</style>
""", unsafe_allow_html=True)

# ---- Sidebar nav ----
with st.sidebar:
    st.markdown("## 🧭 Navigation")
    st.page_link("app.py", label="🔮  Prediction", use_container_width=True)
    st.page_link("pages/1_Analytics.py", label="📊  Analytics Dashboard", use_container_width=True)

st.markdown("""
<div style='text-align:center;padding:0.5rem 0;'>
    <span style='font-size:2.4rem;'>📊</span>
    <span class="hero-text">Analytics Dashboard</span>
</div>
""", unsafe_allow_html=True)

# pages/ is two levels deep → three dirnames to reach repo root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

@st.cache_data
def load_data():
    csv_path = os.path.join(BASE_DIR, 'Dataset', 'WA_Fn-UseC_-HR-Employee-Attrition.csv')
    df = pd.read_csv(csv_path)
    for c in df.select_dtypes(include='object').columns:
        df[c] = df[c].str.strip()
    return df

df = load_data()

# ---- KPIs ----
total = len(df); left = (df['Attrition']=='Yes').sum()
c1,c2,c3,c4 = st.columns(4)
c1.metric("👥 Total Employees", f"{total:,}")
c2.metric("🚪 Left", f"{left:,}")
c3.metric("📉 Attrition Rate", f"{left/total*100:.1f}%")
c4.metric("💰 Avg Income", f"${df['MonthlyIncome'].mean():,.0f}")
st.divider()

# ---- Filter ----
dept = st.selectbox("🔎 Filter by Department",
                    ["All"] + sorted(df['Department'].unique().tolist()))
data = df if dept=="All" else df[df['Department']==dept]

def style_ax(ax, title):
    ax.set_title(title, color='#e2e8f0', fontsize=12, fontweight='bold')
    ax.set_facecolor('#1e293b')
    return ax

# ---- Charts ----
col1,col2 = st.columns(2)
with col1:
    fig,ax = plt.subplots(figsize=(6,4)); fig.patch.set_alpha(0)
    sns.countplot(x='Attrition',data=data,palette=[GREEN,CORAL],ax=ax)
    style_ax(ax,"Attrition Distribution"); st.pyplot(fig)
with col2:
    fig,ax = plt.subplots(figsize=(6,4)); fig.patch.set_alpha(0)
    sns.countplot(x='OverTime',hue='Attrition',data=data,palette=[GREEN,CORAL],ax=ax)
    style_ax(ax,"OverTime vs Attrition"); st.pyplot(fig)

col3,col4 = st.columns(2)
with col3:
    fig,ax = plt.subplots(figsize=(6,4)); fig.patch.set_alpha(0)
    sns.boxplot(x='Attrition',y='MonthlyIncome',data=data,palette=[GREEN,CORAL],ax=ax)
    style_ax(ax,"Income vs Attrition"); st.pyplot(fig)
with col4:
    fig,ax = plt.subplots(figsize=(6,4)); fig.patch.set_alpha(0)
    sns.histplot(data=data,x='Age',hue='Attrition',multiple='stack',palette=[GREEN,CORAL],ax=ax)
    style_ax(ax,"Age vs Attrition"); st.pyplot(fig)

col5,col6 = st.columns(2)
with col5:
    fig,ax = plt.subplots(figsize=(6,5)); fig.patch.set_alpha(0)
    role=data[data['Attrition']=='Yes']['JobRole'].value_counts()
    sns.barplot(x=role.values,y=role.index,palette='magma',ax=ax)
    style_ax(ax,"Attrition by Job Role"); st.pyplot(fig)
with col6:
    fig,ax = plt.subplots(figsize=(6,5)); fig.patch.set_alpha(0)
    sns.countplot(x='JobSatisfaction',hue='Attrition',data=data,palette=[GREEN,CORAL],ax=ax)
    style_ax(ax,"Job Satisfaction vs Attrition"); st.pyplot(fig)

st.divider()
st.subheader("🔥 Correlation Heatmap")
num=df.select_dtypes(include=np.number).drop(
    columns=['EmployeeCount','EmployeeNumber','StandardHours'],errors='ignore')
fig,ax=plt.subplots(figsize=(14,9)); fig.patch.set_alpha(0)
sns.heatmap(num.corr(),cmap='magma',center=0,ax=ax)
st.pyplot(fig)

st.divider()
st.markdown("""
<div style='background:rgba(99,102,241,0.15);padding:1.5rem;border-radius:16px;
border-left:4px solid #8b5cf6;'>
<h3 style='color:#e2e8f0;margin-top:0;'>💡 Key Insights</h3>
<ul style='color:#cbd5e1;'>
<li><b>OverTime</b> employees leave at a far higher rate.</li>
<li>Employees with <b>lower income</b> are more likely to leave.</li>
<li><b>Younger employees</b> show higher attrition.</li>
<li><b>Sales Reps</b> & <b>Lab Technicians</b> have the highest attrition.</li>
<li><b>Low job satisfaction</b> strongly drives attrition.</li>
</ul></div>
""", unsafe_allow_html=True)