<<<<<<< HEAD
# 🏦 Bank Fraud Detection using Machine Learning

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

An end-to-end AI-powered fraud detection system that identifies fraudulent financial transactions in real time using Machine Learning — built as an internship-style industry project.

---

## 📌 Project Overview

A mid-sized digital bank processes over 500,000 transactions daily, with fraud constituting less than 1% of all transactions. This project builds an intelligent fraud detection engine that:

- Flags suspicious transactions in real time (under 100ms latency)
- Provides explainable decisions using SHAP
- Handles extreme class imbalance using SMOTE
- Balances fraud recall vs false positives using cost-sensitive modelling
- Serves predictions via a REST API (FastAPI) and interactive UI (Streamlit)

---

## 🎯 Performance Results

| Metric | Target | Achieved |
|---|---|---|
| Fraud Recall | > 80% | **86.7%** ✅ |
| ROC-AUC | > 0.95 | **0.9807** ✅ |
| Inference Latency | < 100ms | **~27ms** ✅ |
| False Positives | Low | **22** ✅ |
| Cost Reduction | Maximum | **€1,570 saved/batch** ✅ |

---

## 🗂️ Project Structure

```
bank-fraud-detection/
├── data/
│   ├── creditcard.csv          ← Kaggle dataset (not uploaded)
│   ├── processed/              ← Preprocessed train/test splits
│   ├── plots/                  ← EDA and model visualizations
│   └── reports/                ← Drift detection HTML reports
├── models/
│   ├── best_model.pkl          ← Trained XGBoost model
│   ├── best_threshold.pkl      ← Optimized decision threshold
│   ├── cost_optimized_model.pkl
│   ├── cost_optimized_threshold.pkl
│   ├── best_params.pkl         ← Best hyperparameters
│   └── scaler.pkl              ← Fitted StandardScaler
├── src/
│   ├── 01_eda.py               ← Exploratory Data Analysis
│   ├── 02_preprocessing.py     ← Scaling + SMOTE
│   ├── 03_modeling.py          ← Train all 3 models
│   ├── 04_optimization.py      ← Threshold + SHAP + Isolation Forest
│   ├── 05_hyperparameter_tuning.py ← GridSearchCV
│   ├── 06_fastapi_backend.py   ← REST API
│   ├── 07_cost_sensitive.py    ← Cost-sensitive modelling
│   └── 08_drift_detection.py   ← Custom drift detector
├── app/
│   └── app.py                  ← Streamlit UI
├── notebooks/                  ← (optional Jupyter notebooks)
└── README.md
```

---

## 🧠 Models Trained

| Model | Recall | ROC-AUC | False Positives |
|---|---|---|---|
| Logistic Regression | 64.3% | 0.9573 | 13 |
| Random Forest | 75.5% | 0.9581 | 3 |
| XGBoost + SMOTE | 86.7% | 0.9771 | 184 |
| **XGBoost + Tuned Threshold** | **86.7%** | **0.9771** | **22** ✅ |
| XGBoost + GridSearchCV | 85.7% | 0.9807 | 22 |
| Isolation Forest | 34.7% | — | 89 |

---

## 🔧 Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.11+ |
| ML Models | Scikit-learn, XGBoost |
| Imbalance Handling | imbalanced-learn (SMOTE) |
| Explainability | SHAP |
| Hyperparameter Tuning | GridSearchCV |
| API Backend | FastAPI + Uvicorn |
| UI Dashboard | Streamlit |
| Drift Detection | Custom KS-Test detector |
| Data | Pandas, NumPy, SciPy |
| Visualization | Matplotlib, Seaborn |

---

## 📊 Key Features

### 1. Exploratory Data Analysis
- Class imbalance visualization (0.17% fraud)
- Transaction amount distribution by class
- Time-series fraud pattern analysis
- Feature correlation heatmap

### 2. Data Preprocessing
- StandardScaler for Amount and Time
- SMOTE oversampling: 394 → 227,451 fraud samples
- Stratified train/test split (80/20)

### 3. Progressive Modelling
- Stage 1: Logistic Regression + Random Forest
- Stage 2: XGBoost + SMOTE
- Stage 3: Isolation Forest (unsupervised anomaly detection)

### 4. Optimization
- Decision threshold tuning (0.5 → 0.7)
- GridSearchCV hyperparameter tuning
- Cost-sensitive modelling with misclassification cost matrix
- Result: **€1,570 cost savings per batch**

### 5. Explainability (SHAP)
- Feature importance bar chart
- SHAP dot plot showing per-feature impact
- Top features: V14, V10, V4, V17, V12

### 6. Streamlit Dashboard
- Live transaction prediction with sliders
- Batch CSV upload and fraud screening
- Model performance metrics and ROC curve
- All EDA plots embedded

### 7. FastAPI Backend
- `POST /predict` — single transaction scoring
- `POST /predict/batch` — bulk transaction scoring
- `GET /model/info` — model metadata
- `GET /health` — health check
- Auto-generated Swagger docs at `/docs`

### 8. Drift Detection
- KS-Test based feature drift detection
- Simulated future drift analysis
- Auto-generated interactive HTML report
- Retraining recommendations

---

## 🚀 Getting Started

### Prerequisites
- Python 3.11+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/bank-fraud-detection.git
cd bank-fraud-detection

# Create virtual environment
python -m venv fraud_env
fraud_env\Scripts\activate  # Windows
source fraud_env/bin/activate  # Mac/Linux

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn
pip install xgboost imbalanced-learn shap
pip install streamlit fastapi uvicorn pydantic
pip install scipy
```

### Dataset
Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in `data/`.

### Run the Pipeline

```bash
# Step 1: EDA
python src/01_eda.py

# Step 2: Preprocessing
python src/02_preprocessing.py

# Step 3: Train models
python src/03_modeling.py

# Step 4: Optimize
python src/04_optimization.py

# Step 5: Hyperparameter tuning
python src/05_hyperparameter_tuning.py

# Step 6: Cost-sensitive modelling
python src/07_cost_sensitive.py

# Step 7: Drift detection
python src/08_drift_detection.py
```

### Launch Streamlit UI

```bash
streamlit run app/app.py
```

### Launch FastAPI Backend

```bash
python src/06_fastapi_backend.py
# Visit http://localhost:8000/docs
```

---

## 📈 Results Visualization

After running the pipeline, plots are saved to `data/plots/`:

| File | Description |
|---|---|
| `01_class_distribution.png` | Fraud vs Legit count |
| `02_amount_distribution.png` | Transaction amount histograms |
| `03_time_distribution.png` | Fraud patterns over time |
| `04_correlation.png` | Feature-fraud correlation |
| `09_roc_curves.png` | ROC curves for all models |
| `10_threshold_tuning.png` | Recall vs False Positives |
| `12_shap_bar.png` | SHAP feature importance |
| `13_shap_dot.png` | SHAP impact plot |

---

## 💰 Cost-Sensitive Analysis

| Model | Recall | False Positives | Total Cost |
|---|---|---|---|
| Baseline XGBoost | 86.7% | 184 | €3,426 |
| Cost-Weighted XGBoost | 80.6% | 8 | €2,398 |
| **Cost-Optimized** | **86.7%** | **27** | **€1,856** ✅ |

Cost assumptions:
- False Negative (missed fraud): €122 avg loss
- False Positive (blocked customer): €10 review cost

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API status |
| GET | `/health` | Health check |
| GET | `/model/info` | Model metadata |
| POST | `/predict` | Single transaction |
| POST | `/predict/batch` | Bulk transactions |

### Example Request

```bash
POST http://localhost:8000/predict
Content-Type: application/json

{
  "V1": -1.35, "V2": -0.07, "V14": -0.31,
  "Amount_Scaled": 0.24, "Time_Scaled": -1.99
}
```

### Example Response

```json
{
  "status": "success",
  "prediction": {
    "is_fraud": false,
    "fraud_probability": 2.6,
    "risk_level": "LOW",
    "decision": "APPROVE",
    "threshold_used": 0.7
  },
  "action": "Approve transaction",
  "latency_ms": 26.83
}
```

---

## 📅 Weekly Roadmap

| Week | Focus | Status |
|---|---|---|
| Week 1 | Data + EDA | ✅ Done |
| Week 2 | Modelling (LR, RF, XGBoost) | ✅ Done |
| Week 3 | Optimization + SHAP + Tuning | ✅ Done |
| Week 4 | UI + FastAPI + Deployment | ✅ Done |

---

## 🌐 Industry Applications

- **Banks & FinTech** — Real-time transaction fraud detection
- **E-commerce** — Payment fraud prevention
- **Insurance** — Claim fraud detection
- **Telecom** — Subscription fraud detection
- **Crypto Exchanges** — Suspicious wallet activity monitoring

---

## 📚 Dataset

- **Source:** [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Size:** 284,807 transactions
- **Fraud rate:** 0.17% (492 fraud cases)
- **Features:** 30 (V1-V28 PCA-transformed + Amount + Time)

---

## 👩‍💻 Author

**Shirin**
B.Tech Information Technology
Prathyusha Engineering College, Tamil Nadu

---

## 📄 License

This project is licensed under the MIT License.
=======
# bank-fraud-detection
AI-powered real-time bank fraud detection using XGBoost, SMOTE, SHAP, FastAPI and Streamlit
>>>>>>> 0053379a9ad305bbe770c998046d7bf9618f8117
