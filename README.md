# 🏢 Employee Attrition Predictor

> An end-to-end Machine Learning project that predicts whether an employee is likely to leave a company, with an interactive web app and analytics dashboard.

[Live Application Link - ]([https://www.linkedin.com/in/palashhalder07/](https://employee-attrition-predictor-palashhalder.streamlit.app/))

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red.svg)
![ML](https://img.shields.io/badge/Machine%20Learning-Classification-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

---

## 📌 Overview
Employee attrition is costly — replacing an employee can cost 50–200% of their annual salary. This project uses **Supervised Machine Learning** to predict which employees are at risk of leaving, helping HR teams take **proactive retention action**.

## 🎯 Key Features
- 🔮 **Real-time Prediction** — Enter employee details and get an instant attrition risk score
- 📊 **Analytics Dashboard** — Interactive EDA with KPIs, charts, and correlation heatmaps
- 🤖 **3 ML Models Compared** — Logistic Regression, Random Forest, XGBoost
- ⚖️ **Class Imbalance Handled** — SMOTE oversampling for better recall
- 🎨 **Modern UI** — Custom-styled multi-page Streamlit app

## 🛠️ Tech Stack
**Language:** Python
**ML:** Scikit-learn, XGBoost, Imbalanced-learn
**Data:** Pandas, NumPy
**Visualization:** Matplotlib, Seaborn
**Web App:** Streamlit

## 📂 Project Structure

```text
employee-attrition-prediction/
├── data/
│   └── WA_Fn-UseC_-HR-Employee-Attrition.csv
├── notebook/
│   └── attrition_analysis.ipynb
├── app/
│   ├── Home.py
│   └── pages/
│       └── 1_Analytics.py
├── model/
│   ├── attrition_model.pkl
│   ├── scaler.pkl
│   ├── encoders.pkl
│   └── feature_names.pkl
├── .streamlit/
│   └── config.toml
├── requirements.txt
├── .gitignore
└── README.md
```


## 📊 Dataset
**IBM HR Analytics Employee Attrition Dataset** — 1,470 employees, 35 features.
[Kaggle Link](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)

## 🔬 Methodology
1. **EDA** — Explored attrition patterns across age, income, overtime, satisfaction
2. **Preprocessing** — Label encoding, feature scaling, SMOTE for imbalance
3. **Modeling** — Trained & compared 3 classifiers
4. **Evaluation** — Accuracy, F1-Score, ROC-AUC, Confusion Matrix
5. **Deployment** — Interactive Streamlit web app

## 📈 Results
| Model | Accuracy | F1-Score | ROC-AUC |
|-------|----------|----------|---------|
| Logistic Regression | 0.772 | 0.525 | 0.805 |
| Random Forest | 0.854 | 0.377 | 0.XX |
| **XGBoost** ⭐ | **0.850** | **0.389** | **0.792** |


## 💡 Key Insights
- **OverTime** is the strongest predictor of attrition
- Employees with **lower income** and **less tenure** are more likely to leave
- **Low job satisfaction** strongly correlates with turnover

## 🚀 How to Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/Palash1249/Employee-Attrition-Predictor
cd employee-attrition-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the notebook to generate model files (in notebook/)
#    OR ensure model/ folder has the .pkl files

# 4. Launch the app (from project root)
streamlit run app/app.py
```

👤 Author
Palash Halder

[Linkdin](https://www.linkedin.com/in/palashhalder07/)
[GitHub](https://github.com/Palash1249)
