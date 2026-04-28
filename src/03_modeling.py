import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve)
import os
import pickle
import warnings
warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────
BASE = r'C:\Users\user\.vscode\bank-fraud-detection'
PROCESSED_PATH = os.path.join(BASE, 'data', 'processed')
MODELS_PATH = os.path.join(BASE, 'models')
PLOTS_PATH = os.path.join(BASE, 'data', 'plots')
os.makedirs(MODELS_PATH, exist_ok=True)
os.makedirs(PLOTS_PATH, exist_ok=True)

# ── Load Processed Data ────────────────────────────────
print("⏳ Loading processed data...")
X_train = pd.read_csv(os.path.join(PROCESSED_PATH, 'X_train.csv'))
X_test = pd.read_csv(os.path.join(PROCESSED_PATH, 'X_test.csv'))
y_train = pd.read_csv(os.path.join(PROCESSED_PATH, 'y_train.csv')).squeeze()
y_test = pd.read_csv(os.path.join(PROCESSED_PATH, 'y_test.csv')).squeeze()
X_train_smote = pd.read_csv(os.path.join(PROCESSED_PATH, 'X_train_smote.csv'))
y_train_smote = pd.read_csv(os.path.join(PROCESSED_PATH, 'y_train_smote.csv')).squeeze()
print("✅ Data loaded!")
print(f"   Train: {X_train.shape} | Test: {X_test.shape}")
print(f"   SMOTE Train: {X_train_smote.shape}")

# ── Helper: Evaluate Model ─────────────────────────────
def evaluate_model(name, y_test, y_pred, y_prob):
    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    print(classification_report(y_test, y_pred,
                                target_names=['Legit', 'Fraud']))
    auc = round(roc_auc_score(y_test, y_prob), 4)
    cm = confusion_matrix(y_test, y_pred)
    print(f"🎯 ROC-AUC Score: {auc}")
    print(f"✅ Fraud Caught (TP): {cm[1][1]}/98")
    print(f"❌ Fraud Missed (FN): {cm[1][0]}/98")
    print(f"⚠️  False Positives:  {cm[0][1]}")
    recall = round(cm[1][1]/98*100, 1)
    print(f"📈 Fraud Recall: {recall}%")
    return auc, cm

# ── Helper: Plot Confusion Matrix ──────────────────────
def plot_confusion_matrix(cm, name, filename, color):
    plt.figure(figsize=(6,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap=color,
                xticklabels=['Legit', 'Fraud'],
                yticklabels=['Legit', 'Fraud'])
    plt.title(f'Confusion Matrix — {name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_PATH, filename))
    plt.close()
    print(f"✅ Confusion matrix saved: {filename}")

# ── Model 1: Logistic Regression ───────────────────────
print("\n⏳ Training Logistic Regression...")
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)
lr_prob = lr_model.predict_proba(X_test)[:,1]
lr_auc, lr_cm = evaluate_model("Logistic Regression", y_test, lr_pred, lr_prob)
plot_confusion_matrix(lr_cm, "Logistic Regression", "06_cm_lr.png", "Blues")

# ── Model 2: Random Forest ─────────────────────────────
print("\n⏳ Training Random Forest... (2-5 mins)")
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
    class_weight='balanced'
)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_prob = rf_model.predict_proba(X_test)[:,1]
rf_auc, rf_cm = evaluate_model("Random Forest", y_test, rf_pred, rf_prob)
plot_confusion_matrix(rf_cm, "Random Forest", "07_cm_rf.png", "Greens")

# ── Model 3: XGBoost + SMOTE ───────────────────────────
print("\n⏳ Training XGBoost + SMOTE... (2-3 mins)")
xgb_model = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    random_state=42,
    eval_metric='logloss',
    n_jobs=-1
)
xgb_model.fit(X_train_smote, y_train_smote)
xgb_pred = xgb_model.predict(X_test)
xgb_prob = xgb_model.predict_proba(X_test)[:,1]
xgb_auc, xgb_cm = evaluate_model("XGBoost + SMOTE", y_test, xgb_pred, xgb_prob)
plot_confusion_matrix(xgb_cm, "XGBoost + SMOTE", "08_cm_xgb.png", "Oranges")

# ── ROC Curve: All Models ──────────────────────────────
print("\n⏳ Plotting ROC curves...")
plt.figure(figsize=(8,6))
for name, prob, color in [
    ("Logistic Regression", lr_prob, "blue"),
    ("Random Forest", rf_prob, "green"),
    ("XGBoost + SMOTE", xgb_prob, "orange")
]:
    fpr, tpr, _ = roc_curve(y_test, prob)
    auc = roc_auc_score(y_test, prob)
    plt.plot(fpr, tpr, color=color, label=f"{name} (AUC={auc:.4f})")

plt.plot([0,1], [0,1], 'k--', label='Random Classifier')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate (Recall)')
plt.title('ROC Curve — All Models')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_PATH, '09_roc_curves.png'))
plt.close()
print("✅ ROC curve saved: 09_roc_curves.png")

# ── Save Best Model ────────────────────────────────────
print("\n⏳ Saving best model...")
best_recall_xgb = round(xgb_cm[1][1]/98*100, 1)
best_recall_rf = round(rf_cm[1][1]/98*100, 1)

if best_recall_xgb >= best_recall_rf:
    best_model = xgb_model
    best_name = "XGBoost"
else:
    best_model = rf_model
    best_name = "Random Forest"

model_save_path = os.path.join(MODELS_PATH, 'best_model.pkl')
with open(model_save_path, 'wb') as f:
    pickle.dump(best_model, f)
print(f"✅ Best model ({best_name}) saved to models/best_model.pkl")

# ── Final Comparison Table ─────────────────────────────
print("\n" + "="*55)
print("        FINAL MODEL COMPARISON SUMMARY")
print("="*55)
print(f"{'Metric':<25} {'LR':>8} {'RF':>8} {'XGB':>10}")
print("-"*55)
print(f"{'ROC-AUC':<25} {lr_auc:>8} {rf_auc:>8} {xgb_auc:>10}")
print(f"{'Fraud Recall %':<25} {round(lr_cm[1][1]/98*100,1):>8} {round(rf_cm[1][1]/98*100,1):>8} {round(xgb_cm[1][1]/98*100,1):>10}")
print(f"{'Fraud Caught (TP)':<25} {lr_cm[1][1]:>8} {rf_cm[1][1]:>8} {xgb_cm[1][1]:>10}")
print(f"{'Fraud Missed (FN)':<25} {lr_cm[1][0]:>8} {rf_cm[1][0]:>8} {xgb_cm[1][0]:>10}")
print(f"{'False Positives':<25} {lr_cm[0][1]:>8} {rf_cm[0][1]:>8} {xgb_cm[0][1]:>10}")
print("="*55)
print(f"\n🏆 Best Model: {best_name}")

if round(xgb_cm[1][1]/98*100, 1) >= 80:
    print("🎉 TARGET ACHIEVED! Fraud Recall > 80%!")
else:
    print(f"⚠️ Recall at {round(xgb_cm[1][1]/98*100,1)}% — we'll optimize in Week 3!")

print("\n🎉 Modeling Complete!")