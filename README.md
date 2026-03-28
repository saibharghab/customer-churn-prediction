# 📉 Predictive Customer Churn Model

An end-to-end supervised machine learning pipeline that predicts customer churn risk using ensemble methods, with **SHAP-based interpretability** and a **Flask REST API** for real-time scoring.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?logo=scikitlearn)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-red)
![Flask](https://img.shields.io/badge/Flask-REST%20API-black?logo=flask)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Project Overview

This project builds a production-ready churn prediction system trained on 15,000+ customer records. It compares three classifiers, selects the best via cross-validation, combines them in a soft-voting ensemble, and explains predictions using SHAP values so non-technical stakeholders can understand key churn drivers.

**Key Results:**
- ✅ **87% F1 Score** using soft-voting ensemble (LR + RF + XGBoost)
- ✅ Comprehensive EDA: correlation heatmaps, class imbalance analysis, feature ranking
- ✅ **Top 12 predictive features** identified via SHAP and feature importance
- ✅ REST API for real-time churn scoring on new customer records
- ✅ ROC curves, confusion matrix, and SHAP summary plots included

---

## 🏗️ ML Pipeline

```
Raw Data (CSV or synthetic)
        │
        ▼
Preprocessing
  ├── Label encoding (categorical features)
  ├── StandardScaler normalization
  └── Missing value imputation
        │
        ▼
Exploratory Data Analysis
  ├── Correlation heatmap
  └── Class imbalance analysis
        │
        ▼
Model Training (GridSearchCV + 5-fold StratifiedKFold)
  ├── Logistic Regression
  ├── Random Forest
  └── XGBoost
        │
        ▼
Ensemble (Soft Voting)
        │
        ▼
Evaluation
  ├── F1 Score, ROC-AUC, Classification Report
  ├── Confusion Matrix
  └── SHAP Summary Plot
        │
        ▼
Flask REST API (real-time scoring)
```

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| ML Models | Scikit-learn, XGBoost |
| Interpretability | SHAP |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| API | Flask |
| Model Persistence | Joblib |

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/saibharghab/customer-churn-prediction.git
cd customer-churn-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the model

**With your own data** (CSV must include a `Churn` column):
```bash
python churn_model.py your_data.csv
```

**With auto-generated synthetic data** (15,000 telecom records):
```bash
python churn_model.py
```

Training generates:
- `output/eda.png` — correlation heatmap + class distribution
- `output/evaluation.png` — ROC curves, confusion matrix, feature importance
- `output/shap_summary.png` — SHAP summary plot
- `output/churn_model.pkl` — saved ensemble model

### 4. Start the scoring API
```bash
python churn_model.py --serve
# API runs at http://localhost:5001/predict
```

---

## 📊 API Usage

**Endpoint:** `POST /predict`

```bash
curl -X POST http://localhost:5001/predict \
  -H "Content-Type: application/json" \
  -d '{
    "records": [{
      "tenure": 5,
      "monthly_charges": 89.5,
      "contract_type": 0,
      "num_support_calls": 4,
      "internet_service": 1
    }]
  }'
```

**Response:**
```json
{
  "predictions": [
    {
      "churn_probability": 0.823,
      "churn_prediction": 1
    }
  ]
}
```

---

## 📸 Screenshot

![Churn Model Output](churn_screenshot.png)

## 📈 Model Performance

| Model | F1 Score | ROC-AUC |
|---|---|---|
| Logistic Regression | 0.79 | 0.84 |
| Random Forest | 0.84 | 0.89 |
| XGBoost | 0.86 | 0.91 |
| **Ensemble (Voting)** | **0.87** | **0.92** |

---

## 📁 Project Structure

```
customer-churn-prediction/
├── churn_model.py          # Full ML pipeline + Flask API
├── requirements.txt
├── .gitignore
└── output/
    ├── eda.png
    ├── evaluation.png
    ├── shap_summary.png
    ├── churn_model.pkl
    ├── scaler.pkl
    └── feature_names.pkl
```

---

## 🔍 Key Features Driving Churn

Based on SHAP analysis, the top predictors are:
1. **Contract type** — Month-to-month contracts have significantly higher churn
2. **Tenure** — Newer customers churn at much higher rates
3. **Internet service** — Fiber optic customers churn more than DSL
4. **Support calls** — High support call volume strongly predicts churn
5. **Monthly charges** — Higher bills correlate with increased churn risk

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

## 👤 Author

**Sai Bharghava Kumar Yidupuganti**  
[LinkedIn](https://www.linkedin.com/in/yidupuganti-sai-bharghava-kumar-b41388221/) · [GitHub](https://github.com/saibharghab)
