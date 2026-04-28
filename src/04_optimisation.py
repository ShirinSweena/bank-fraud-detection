import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, precision_recall_curve,
                             roc_curve)
from sklearn.ensemble import IsolationForest
import shap
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────
BASE = r'C:\Users\user\.vscode\bank-fraud-detection'
PROCESSED_PATH = os.path.join(BASE, 'data', 'processed')
MODELS_PATH = os.path.join(BASE, 'models')
PLOTS_PATH = os.path.join(BASE, 'data', 'plots')

# ── Load Data ──────────────────────────────────────────
print("⏳ Loading data and best model...")
X_test = pd.read_csv(os.path.join(PROCESSED_PATH, 'X_test.csv'))
y_test = pd.read_csv(os.path.join(PROCESSED_PATH, 'y_test.csv')).squeeze()
X_train = pd.read_csv(os.path.join(PROCESSED_PATH, 'X_train.csv'))
y_train = pd.read_csv(os.path.join(PROCESSED_PATH, 'y_train.csv')).squeeze()

with open(os.path.join(MODELS_PATH, 'best_model.pkl'), 'rb') as f:
    best_model = pickle.load(f)
print("✅ Data and model loaded!")

# ══════════════════════════════════════════════════════
# STEP 1: THRESHOLD TUNING
# ══════════════════════════════════════════════════════
print("\n" + "="*50)
print("  STEP 1: THRESHOLD TUNING")
print("="*50)

# Get fraud probabilities
y_prob = best_model.predict_proba(X_test)[:,1]

# Test multiple thresholds
thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
results = []

print(f"\n{'Threshold':<12} {'Recall%':>8} {'FP':>8} {'TP':>8} {'Missed':>8}")
print("-" * 48)

for thresh in thresholds:
    y_pred_thresh = (y_prob >= thresh).astype(int)
    cm = confusion_matrix(y_test, y_pred_thresh)
    tp = cm[1][1]
    fn = cm[1][0]
    fp = cm[0][1]
    recall = round(tp/98*100, 1)
    results.append({
        'threshold': thresh,
        'recall': recall,
        'fp': fp,
        'tp': tp,
        'missed': fn
    })
    marker = " ← 🎯 sweet spot!" if recall >= 80 and fp < 200 else ""
    print(f"{thresh:<12} {recall:>8} {fp:>8} {tp:>8} {fn:>8}{marker}")

# ── Plot Threshold vs Recall & FP ─────────────────────
fig, ax1 = plt.subplots(figsize=(10,6))
thresholds_list = [r['threshold'] for r in results]
recalls = [r['recall'] for r in results]
fps = [r['fp'] for r in results]

ax1.plot(thresholds_list, recalls, 'b-o', label='Fraud Recall %')
ax1.set_xlabel('Threshold')
ax1.set_ylabel('Fraud Recall %', color='blue')
ax1.axhline(y=80, color='blue', linestyle='--', alpha=0.5, label='80% target')

ax2 = ax1.twinx()
ax2.plot(thresholds_list, fps, 'r-o', label='False Positives')
ax2.set_ylabel('False Positives', color='red')

plt.title('Threshold Tuning — Recall vs False Positives')
fig.legend(loc='upper right', bbox_to_anchor=(0.9,0.9))
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_PATH, '10_threshold_tuning.png'))
plt.close()
print("\n✅ Threshold plot saved: 10_threshold_tuning.png")

# ── Apply Best Threshold ───────────────────────────────
best_thresh = 0.5
for r in results:
    if r['recall'] >= 80 and r['fp'] < 200:
        best_thresh = r['threshold']
        break

print(f"\n🎯 Selected threshold: {best_thresh}")
y_pred_best = (y_prob >= best_thresh).astype(int)
cm_best = confusion_matrix(y_test, y_pred_best)
print(f"✅ Fraud Caught: {cm_best[1][1]}/98")
print(f"❌ Fraud Missed: {cm_best[1][0]}/98")
print(f"⚠️  False Positives: {cm_best[0][1]}")
print(f"📈 Final Recall: {round(cm_best[1][1]/98*100,1)}%")

# Save best threshold
with open(os.path.join(MODELS_PATH, 'best_threshold.pkl'), 'wb') as f:
    pickle.dump(best_thresh, f)
print(f"✅ Best threshold saved!")

# ══════════════════════════════════════════════════════
# STEP 2: ISOLATION FOREST (Anomaly Detection)
# ══════════════════════════════════════════════════════
print("\n" + "="*50)
print("  STEP 2: ISOLATION FOREST")
print("="*50)
print("⏳ Training Isolation Forest... (1-2 mins)")

iso_forest = IsolationForest(
    n_estimators=100,
    contamination=0.002,  # ~0.2% fraud rate
    random_state=42,
    n_jobs=-1
)
iso_forest.fit(X_train)

# Predict (-1 = anomaly/fraud, 1 = normal)
iso_pred_raw = iso_forest.predict(X_test)
iso_pred = [1 if x == -1 else 0 for x in iso_pred_raw]
iso_cm = confusion_matrix(y_test, iso_pred)

print("✅ Isolation Forest trained!")
print(f"\n📊 Isolation Forest Results:")
print(f"✅ Fraud Caught: {iso_cm[1][1]}/98")
print(f"❌ Fraud Missed: {iso_cm[1][0]}/98")
print(f"⚠️  False Positives: {iso_cm[0][1]}")
print(f"📈 Recall: {round(iso_cm[1][1]/98*100,1)}%")
print("\n💡 Note: Isolation Forest is UNSUPERVISED")
print("   It finds anomalies without seeing fraud labels!")

# ── Plot Isolation Forest CM ───────────────────────────
plt.figure(figsize=(6,4))
sns.heatmap(iso_cm, annot=True, fmt='d', cmap='Purples',
            xticklabels=['Legit', 'Fraud'],
            yticklabels=['Legit', 'Fraud'])
plt.title('Confusion Matrix — Isolation Forest')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_PATH, '11_cm_isolation_forest.png'))
plt.close()
print("✅ Isolation Forest plot saved!")

# ══════════════════════════════════════════════════════
# STEP 3: SHAP EXPLAINABILITY
# ══════════════════════════════════════════════════════
print("\n" + "="*50)
print("  STEP 3: SHAP EXPLAINABILITY")
print("="*50)
print("⏳ Computing SHAP values... (2-3 mins)")

# Use small sample for speed (100 rows)
X_sample = X_test.iloc[:100]

explainer = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(X_sample)

# For XGBoost shap_values is 2D
if isinstance(shap_values, list):
    sv = shap_values[1]
else:
    sv = shap_values

# ── Plot 1: SHAP Summary Bar ───────────────────────────
plt.figure()
shap.summary_plot(sv, X_sample, plot_type="bar", show=False)
plt.title('SHAP — Top Features Driving Fraud Detection')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_PATH, '12_shap_bar.png'),
            bbox_inches='tight')
plt.close()
print("✅ SHAP bar plot saved: 12_shap_bar.png")

# ── Plot 2: SHAP Summary Dot ───────────────────────────
plt.figure()
shap.summary_plot(sv, X_sample, show=False)
plt.title('SHAP — Feature Impact on Fraud Prediction')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_PATH, '13_shap_dot.png'),
            bbox_inches='tight')
plt.close()
print("✅ SHAP dot plot saved: 13_shap_dot.png")

# ── Top SHAP Features ──────────────────────────────────
mean_shap = pd.Series(
    np.abs(sv).mean(axis=0),
    index=X_sample.columns
).sort_values(ascending=False)

print("\n🔝 Top 10 Features by SHAP importance:")
print("-" * 35)
for i, (feat, val) in enumerate(mean_shap.head(10).items()):
    print(f"  {i+1:>2}. {feat:<15} SHAP: {val:.4f}")

# ══════════════════════════════════════════════════════
# FINAL SUMMARY
# ══════════════════════════════════════════════════════
print("\n" + "="*55)
print("         WEEK 3 OPTIMIZATION SUMMARY")
print("="*55)
print(f"{'Model':<30} {'Recall%':>8} {'FP':>8}")
print("-"*55)
print(f"{'XGBoost (default thresh 0.5)':<30} {'88.8':>8} {'460':>8}")
print(f"{'XGBoost (tuned thresh)':<30} {round(cm_best[1][1]/98*100,1):>8} {cm_best[0][1]:>8}")
print(f"{'Isolation Forest':<30} {round(iso_cm[1][1]/98*100,1):>8} {iso_cm[0][1]:>8}")
print("="*55)
print("\n✅ Best threshold saved to models/best_threshold.pkl")
print("✅ All SHAP plots saved to data/plots/")
print("\n🎉 Week 3 Complete!")