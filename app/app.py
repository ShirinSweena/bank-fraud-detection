import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
import warnings
warnings.filterwarnings('ignore')

# ── Page Config ────────────────────────────────────────
st.set_page_config(
    page_title="Bank Fraud Detection",
    page_icon="🏦",
    layout="wide"
)

# ── Paths ──────────────────────────────────────────────
BASE = r'C:\Users\user\.vscode\bank-fraud-detection'
MODELS_PATH = os.path.join(BASE, 'models')
PROCESSED_PATH = os.path.join(BASE, 'data', 'processed')
PLOTS_PATH = os.path.join(BASE, 'data', 'plots')

# ── Load Model and Data ────────────────────────────────
@st.cache_resource
def load_model():
    with open(os.path.join(MODELS_PATH, 'best_model.pkl'), 'rb') as f:
        model = pickle.load(f)
    with open(os.path.join(MODELS_PATH, 'best_threshold.pkl'), 'rb') as f:
        threshold = pickle.load(f)
    return model, threshold

@st.cache_data
def load_data():
    X_test = pd.read_csv(os.path.join(PROCESSED_PATH, 'X_test.csv'))
    y_test = pd.read_csv(os.path.join(PROCESSED_PATH, 'y_test.csv')).squeeze()
    return X_test, y_test

model, threshold = load_model()
X_test, y_test = load_data()

# ── Sidebar ────────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/color/96/bank.png", width=80)
st.sidebar.title("🏦 Fraud Detection")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate",
    ["🏠 Dashboard", "🔍 Predict Transaction", "📊 Model Performance", "📈 EDA Plots", "📂 Batch Prediction"]
)
st.sidebar.markdown("---")
st.sidebar.markdown("**Model:** XGBoost + SMOTE")
st.sidebar.markdown(f"**Threshold:** {threshold}")
st.sidebar.markdown("**Recall:** 86.7%")
st.sidebar.markdown("**ROC-AUC:** 0.9771")

# ══════════════════════════════════════════════════════
# PAGE 1: DASHBOARD
# ══════════════════════════════════════════════════════
if page == "🏠 Dashboard":
    st.title("🏦 Bank Fraud Detection System")
    st.markdown("### AI-powered real-time fraud detection using Machine Learning")
    st.markdown("---")

    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Transactions", "284,807", "Dataset size")
    with col2:
        st.metric("Fraud Cases", "492", "0.17% of total")
    with col3:
        st.metric("Model Recall", "86.7%", "Above 80% target ✅")
    with col4:
        st.metric("ROC-AUC Score", "0.9771", "Excellent ✅")

    st.markdown("---")

    # Project overview
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 🎯 Project Goal")
        st.info("""
        Detect fraudulent credit card transactions in real-time
        using Machine Learning to protect customers and minimize
        financial losses for banks.
        """)

        st.markdown("### 🔧 Models Trained")
        st.markdown("""
        | Model | Recall | ROC-AUC |
        |---|---|---|
        | Logistic Regression | 64.3% | 0.9573 |
        | Random Forest | 75.5% | 0.9581 |
        | **XGBoost + SMOTE** | **86.7%** | **0.9771** |
        """)

    with col2:
        st.markdown("### 📋 Key Challenges Solved")
        st.success("""
        ✅ **Imbalanced Data** → Solved with SMOTE

        ✅ **Low Recall** → Solved with XGBoost

        ✅ **False Positives** → Solved with Threshold Tuning

        ✅ **Explainability** → Solved with SHAP
        """)

        st.markdown("### 🚀 Weekly Progress")
        st.markdown("""
        - **Week 1** → Data + EDA ✅
        - **Week 2** → Modeling ✅
        - **Week 3** → Optimization + SHAP ✅
        - **Week 4** → Deployment ✅
        """)

# ══════════════════════════════════════════════════════
# PAGE 2: PREDICT TRANSACTION
# ══════════════════════════════════════════════════════
elif page == "🔍 Predict Transaction":
    st.title("🔍 Predict Transaction")
    st.markdown("Enter transaction details to check if it's fraudulent.")
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Transaction Details")
        amount_scaled = st.slider("Amount (Scaled)", -5.0, 15.0, 0.0, 0.1)
        time_scaled = st.slider("Time (Scaled)", -3.0, 3.0, 0.0, 0.1)
        st.markdown("### Key Features (V1-V10)")
        v1 = st.slider("V1", -10.0, 10.0, 0.0, 0.1)
        v2 = st.slider("V2", -10.0, 10.0, 0.0, 0.1)
        v3 = st.slider("V3", -10.0, 10.0, 0.0, 0.1)
        v4 = st.slider("V4", -10.0, 10.0, 0.0, 0.1)
        v5 = st.slider("V5", -10.0, 10.0, 0.0, 0.1)

    with col2:
        st.markdown("### More Features (V11-V28)")
        v6  = st.slider("V6",  -10.0, 10.0, 0.0, 0.1)
        v7  = st.slider("V7",  -10.0, 10.0, 0.0, 0.1)
        v8  = st.slider("V8",  -10.0, 10.0, 0.0, 0.1)
        v9  = st.slider("V9",  -10.0, 10.0, 0.0, 0.1)
        v10 = st.slider("V10", -10.0, 10.0, 0.0, 0.1)
        v11 = st.slider("V11", -10.0, 10.0, 0.0, 0.1)
        v12 = st.slider("V12", -10.0, 10.0, 0.0, 0.1)
        v13 = st.slider("V13", -10.0, 10.0, 0.0, 0.1)
        v14 = st.slider("V14", -10.0, 10.0, 0.0, 0.1)

    st.markdown("---")

    # Auto-fill remaining features as 0
    features = {
        'V1': v1, 'V2': v2, 'V3': v3, 'V4': v4, 'V5': v5,
        'V6': v6, 'V7': v7, 'V8': v8, 'V9': v9, 'V10': v10,
        'V11': v11, 'V12': v12, 'V13': v13, 'V14': v14,
        'V15': 0.0, 'V16': 0.0, 'V17': 0.0, 'V18': 0.0,
        'V19': 0.0, 'V20': 0.0, 'V21': 0.0, 'V22': 0.0,
        'V23': 0.0, 'V24': 0.0, 'V25': 0.0, 'V26': 0.0,
        'V27': 0.0, 'V28': 0.0,
        'Amount_Scaled': amount_scaled,
        'Time_Scaled': time_scaled
    }

    input_df = pd.DataFrame([features])

    if st.button("🔍 Analyze Transaction", type="primary"):
        fraud_prob = model.predict_proba(input_df)[:,1][0]
        is_fraud = fraud_prob >= threshold

        st.markdown("---")
        st.markdown("### 🎯 Prediction Result")

        col1, col2, col3 = st.columns(3)
        with col1:
            if is_fraud:
                st.error("🚨 FRAUDULENT TRANSACTION DETECTED!")
            else:
                st.success("✅ LEGITIMATE TRANSACTION")
        with col2:
            st.metric("Fraud Probability", f"{fraud_prob*100:.2f}%")
        with col3:
            st.metric("Decision Threshold", f"{threshold*100:.0f}%")

        # Probability bar
        st.markdown("### 📊 Fraud Probability Meter")
        st.progress(float(fraud_prob))

        if is_fraud:
            st.warning(f"""
            ⚠️ **Action Required:**
            This transaction has been flagged with {fraud_prob*100:.1f}% fraud probability.
            Recommended: Block transaction and notify customer immediately.
            """)
        else:
            st.info(f"""
            ℹ️ **Transaction Cleared:**
            Low fraud probability of {fraud_prob*100:.1f}%.
            Transaction can proceed normally.
            """)

# ══════════════════════════════════════════════════════
# PAGE 3: MODEL PERFORMANCE
# ══════════════════════════════════════════════════════
elif page == "📊 Model Performance":
    st.title("📊 Model Performance")
    st.markdown("---")

    # Get predictions
    y_prob = model.predict_proba(X_test)[:,1]
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Confusion Matrix")
        fig, ax = plt.subplots(figsize=(6,4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges',
                    xticklabels=['Legit', 'Fraud'],
                    yticklabels=['Legit', 'Fraud'], ax=ax)
        ax.set_ylabel('Actual')
        ax.set_xlabel('Predicted')
        ax.set_title('XGBoost + SMOTE (Tuned)')
        st.pyplot(fig)

    with col2:
        st.markdown("### ROC Curve")
        fig, ax = plt.subplots(figsize=(6,4))
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, color='orange', label=f'XGBoost (AUC={auc:.4f})')
        ax.plot([0,1], [0,1], 'k--', label='Random')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curve')
        ax.legend()
        st.pyplot(fig)

    st.markdown("---")
    st.markdown("### 📋 Detailed Metrics")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("True Positives", cm[1][1], "Fraud caught")
    with col2:
        st.metric("False Negatives", cm[1][0], "Fraud missed")
    with col3:
        st.metric("False Positives", cm[0][1], "Legit flagged")
    with col4:
        st.metric("True Negatives", cm[0][0], "Legit cleared")

# ══════════════════════════════════════════════════════
# PAGE 4: EDA PLOTS
# ══════════════════════════════════════════════════════
elif page == "📈 EDA Plots":
    st.title("📈 Exploratory Data Analysis")
    st.markdown("---")

    plots = {
        "Class Distribution": "01_class_distribution.png",
        "Amount Distribution": "02_amount_distribution.png",
        "Time Distribution": "03_time_distribution.png",
        "Feature Correlation": "04_correlation.png",
        "Amount Box Plot": "05_boxplot.png",
        "Threshold Tuning": "10_threshold_tuning.png",
        "SHAP Feature Importance": "12_shap_bar.png",
        "SHAP Impact Plot": "13_shap_dot.png"
    }

    for title, filename in plots.items():
        path = os.path.join(PLOTS_PATH, filename)
        if os.path.exists(path):
            st.markdown(f"### {title}")
            st.image(path)
            st.markdown("---")

# ══════════════════════════════════════════════════════
# PAGE 5: BATCH PREDICTION
# ══════════════════════════════════════════════════════
elif page == "📂 Batch Prediction":
    st.title("📂 Batch Transaction Screening")
    st.markdown("Upload a CSV file of transactions to screen them all for fraud instantly.")
    st.markdown("---")

    # ── Expected Format Info ───────────────────────────
    with st.expander("📋 What format should my CSV be in?"):
        st.markdown("""
        Your CSV must contain these columns:
        - `V1` to `V28` — transaction features
        - `Amount_Scaled` — scaled transaction amount
        - `Time_Scaled` — scaled transaction time

        **Don't have scaled columns?** No problem — tick the box below
        and upload with raw `Amount` and `Time` columns instead!
        """)
        st.markdown("**Example format:**")
        sample = pd.DataFrame([{
            'V1': -1.35, 'V2': -0.07, 'V3': 2.53, 'V4': 1.37,
            'V5': -0.33, 'V6': 0.46, 'V7': 0.23, 'V8': 0.09,
            'V9': 0.36, 'V10': 0.09, 'V11': -0.55, 'V12': -0.61,
            'V13': -0.99, 'V14': -0.31, 'V15': 1.46, 'V16': -0.47,
            'V17': 0.20, 'V18': 0.02, 'V19': 0.40, 'V20': 0.25,
            'V21': -0.01, 'V22': 0.27, 'V23': -0.11, 'V24': 0.06,
            'V25': 0.12, 'V26': -0.18, 'V27': 0.13, 'V28': -0.02,
            'Amount_Scaled': 0.24, 'Time_Scaled': -1.99
        }])
        st.dataframe(sample)

        # Download sample CSV
        csv_sample = sample.to_csv(index=False)
        st.download_button(
            label="⬇️ Download Sample CSV",
            data=csv_sample,
            file_name="sample_transaction.csv",
            mime="text/csv"
        )

    st.markdown("---")

    # ── Raw Amount/Time Option ─────────────────────────
    has_raw = st.checkbox(
        "My CSV has raw Amount and Time columns (not scaled)",
        value=False
    )

    # ── File Upload ────────────────────────────────────
    uploaded_file = st.file_uploader(
        "📁 Upload your transactions CSV",
        type=["csv"]
    )

    if uploaded_file is not None:
        # Load uploaded data
        df_upload = pd.read_csv(uploaded_file)

        st.markdown("### 👀 Preview of Uploaded Data")
        st.dataframe(df_upload.head())
        st.markdown(f"**Total rows:** {len(df_upload):,} | **Columns:** {df_upload.shape[1]}")
        st.markdown("---")

        # ── Scale if raw ───────────────────────────────
        if has_raw:
            if 'Amount' in df_upload.columns and 'Time' in df_upload.columns:
                with open(os.path.join(MODELS_PATH, 'scaler.pkl'), 'rb') as f:
                    scaler = pickle.load(f)
                df_upload['Amount_Scaled'] = scaler.fit_transform(df_upload[['Amount']])
                df_upload['Time_Scaled'] = scaler.fit_transform(df_upload[['Time']])
                df_upload = df_upload.drop(['Amount', 'Time'], axis=1)
                st.success("✅ Amount and Time scaled automatically!")
            else:
                st.error("❌ Could not find 'Amount' and 'Time' columns!")
                st.stop()

        # ── Drop Class column if present ───────────────
        if 'Class' in df_upload.columns:
            df_upload = df_upload.drop('Class', axis=1)
            st.info("ℹ️ 'Class' column removed — we'll predict it!")

        # ── Validate Columns ───────────────────────────
        expected_cols = X_test.columns.tolist()
        missing_cols = [c for c in expected_cols if c not in df_upload.columns]

        if missing_cols:
            st.error(f"❌ Missing columns: {missing_cols}")
            st.stop()

        # ── Run Predictions ────────────────────────────
        if st.button("🚀 Run Fraud Detection", type="primary"):
            with st.spinner("⏳ Analyzing transactions..."):
                df_input = df_upload[expected_cols]
                fraud_probs = model.predict_proba(df_input)[:,1]
                fraud_preds = (fraud_probs >= threshold).astype(int)

            # ── Results ───────────────────────────────
            df_results = df_upload.copy()
            df_results['Fraud_Probability'] = (fraud_probs * 100).round(2)
            df_results['Prediction'] = fraud_preds
            df_results['Status'] = df_results['Prediction'].map({
                0: '✅ Legit',
                1: '🚨 Fraud'
            })

            st.markdown("---")
            st.markdown("### 🎯 Screening Results")

            # Summary metrics
            total = len(df_results)
            fraud_count = fraud_preds.sum()
            legit_count = total - fraud_count
            fraud_rate = round(fraud_count/total*100, 2)

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Screened", f"{total:,}")
            with col2:
                st.metric("Fraud Detected", f"{fraud_count:,}", f"{fraud_rate}%")
            with col3:
                st.metric("Legitimate", f"{legit_count:,}")
            with col4:
                st.metric("Fraud Rate", f"{fraud_rate}%")

            st.markdown("---")

            # ── Fraud transactions only ────────────────
            fraud_only = df_results[df_results['Prediction']==1][
                ['Fraud_Probability', 'Status'] + ['V1','V2','V3','V4','V14']
            ].sort_values('Fraud_Probability', ascending=False)