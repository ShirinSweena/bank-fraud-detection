import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, make_scorer, recall_score)
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────
BASE = r'C:\Users\user\.vscode\bank-fraud-detection'
PROCESSED_PATH = os.path.join(BASE, 'data', 'processed')
MODELS_PATH = os.path.join(BASE, 'models')

# ── Load Data ──────────────────────────────────────────
print("⏳ Loading data...")
X_train_smote = pd.read_csv(os.path.join(PROCESSED_PATH, 'X_train_smote.csv'))
y_train_smote = pd.read_csv(os.path.join(PROCESSED_PATH, 'y_train_smote.csv')).squeeze()
X_test = pd.read_csv(os.path.join(PROCESSED_PATH, 'X_test.csv'))
y_test = pd.read_csv(os.path.join(PROCESSED_PATH, 'y_test.csv')).squeeze()
print(f"✅ Data loaded!")
print(f"   SMOTE Train: {X_train_smote.shape}")
print(f"   Test: {X_test.shape}")

# ── Baseline XGBoost (before tuning) ──────────────────
print("\n⏳ Training baseline XGBoost...")
baseline = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    random_state=42,
    eval_metric='logloss',
    n_jobs=-1
)
baseline.fit(X_train_smote, y_train_smote)
base_prob = baseline.predict_proba(X_test)[:,1]

# Load saved threshold
with open(os.path.join(MODELS_PATH, 'best_threshold.pkl'), 'rb') as f:
    threshold = pickle.load(f)

base_pred = (base_prob >= threshold).astype(int)
base_cm = confusion_matrix(y_test, base_pred)
base_auc = roc_auc_score(y_test, base_prob)
base_recall = round(base_cm[1][1]/98*100, 1)

print(f"✅ Baseline Results:")
print(f"   ROC-AUC:  {base_auc:.4f}")
print(f"   Recall:   {base_recall}%")
print(f"   FP:       {base_cm[0][1]}")

# ── Define Parameter Grid ──────────────────────────────
print("\n📋 Setting up parameter grid...")

# Laptop-friendly grid (not too many combinations)
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [3, 4, 5],
    'learning_rate': [0.05, 0.1, 0.2],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}

total_combinations = 1
for v in param_grid.values():
    total_combinations *= len(v)
print(f"✅ Total combinations to try: {total_combinations}")
print(f"   This may take 15-30 mins on your laptop...")

# ── Custom Scorer (maximize fraud recall) ─────────────
fraud_recall_scorer = make_scorer(
    recall_score,
    pos_label=1
)

# ── GridSearchCV ───────────────────────────────────────
print("\n⏳ Running GridSearchCV... (please wait)")

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

xgb = XGBClassifier(
    random_state=42,
    eval_metric='logloss',
    n_jobs=-1
)

grid_search = GridSearchCV(
    estimator=xgb,
    param_grid=param_grid,
    scoring=fraud_recall_scorer,  # optimize for fraud recall!
    cv=cv,
    verbose=1,                    # shows progress
    n_jobs=-1
)

grid_search.fit(X_train_smote, y_train_smote)

print("\n✅ GridSearchCV Complete!")
print(f"\n🏆 Best Parameters Found:")
for param, value in grid_search.best_params_.items():
    print(f"   {param}: {value}")
print(f"\n🎯 Best CV Recall Score: {round(grid_search.best_score_*100, 2)}%")

# ── Evaluate Tuned Model ───────────────────────────────
print("\n⏳ Evaluating tuned model on test set...")
best_xgb = grid_search.best_estimator_
tuned_prob = best_xgb.predict_proba(X_test)[:,1]
tuned_pred = (tuned_prob >= threshold).astype(int)
tuned_cm = confusion_matrix(y_test, tuned_pred)
tuned_auc = roc_auc_score(y_test, tuned_prob)
tuned_recall = round(tuned_cm[1][1]/98*100, 1)

print(f"\n📊 Classification Report — Tuned XGBoost:")
print(classification_report(y_test, tuned_pred,
                            target_names=['Legit', 'Fraud']))

# ── Before vs After Comparison ─────────────────────────
print("\n" + "="*52)
print("      BEFORE vs AFTER TUNING")
print("="*52)
print(f"{'Metric':<25} {'Baseline':>12} {'Tuned':>12}")
print("-"*52)
print(f"{'ROC-AUC':<25} {base_auc:>12.4f} {tuned_auc:>12.4f}")
print(f"{'Fraud Recall %':<25} {base_recall:>12} {tuned_recall:>12}")
print(f"{'Fraud Caught (TP)':<25} {base_cm[1][1]:>12} {tuned_cm[1][1]:>12}")
print(f"{'Fraud Missed (FN)':<25} {base_cm[1][0]:>12} {tuned_cm[1][0]:>12}")
print(f"{'False Positives':<25} {base_cm[0][1]:>12} {tuned_cm[0][1]:>12}")
print("="*52)

# ── Save Tuned Model ───────────────────────────────────
print("\n⏳ Saving tuned model...")

# Save as best model if better than baseline
if tuned_recall >= base_recall:
    with open(os.path.join(MODELS_PATH, 'best_model.pkl'), 'wb') as f:
        pickle.dump(best_xgb, f)
    print("✅ Tuned model saved as best_model.pkl!")
    print(f"   Improvement: {base_recall}% → {tuned_recall}% recall")
else:
    print("⚠️ Tuned model didn't improve — keeping original!")
    print(f"   Baseline recall: {base_recall}%")
    print(f"   Tuned recall:    {tuned_recall}%")

# Save best params for reference
params_path = os.path.join(MODELS_PATH, 'best_params.pkl')
with open(params_path, 'wb') as f:
    pickle.dump(grid_search.best_params_, f)
print("✅ Best parameters saved to models/best_params.pkl")

print("\n🎉 Hyperparameter Tuning Complete!")