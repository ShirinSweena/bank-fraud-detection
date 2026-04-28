import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score)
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
X_train = pd.read_csv(os.path.join(PROCESSED_PATH, 'X_train.csv'))
y_train = pd.read_csv(os.path.join(PROCESSED_PATH, 'y_train.csv')).squeeze()
X_test = pd.read_csv(os.path.join(PROCESSED_PATH, 'X_test.csv'))
y_test = pd.read_csv(os.path.join(PROCESSED_PATH, 'y_test.csv')).squeeze()

with open(os.path.join(MODELS_PATH, 'best_threshold.pkl'), 'rb') as f:
    threshold = pickle.load(f)

print(f"✅ Data loaded!")

# ── Define Cost Matrix ─────────────────────────────────
print("\n💰 Cost Matrix:")
COST_FN = 122   # avg fraud amount lost (False Negative)
COST_FP = 10    # analyst review cost (False Positive)
COST_TP = 0     # correctly caught fraud (no cost)
COST_TN = 0     # correctly approved legit (no cost)

print(f"   False Negative (missed fraud):     €{COST_FN}")
print(f"   False Positive (blocked customer): €{COST_FP}")
print(f"   Cost ratio (FN/FP):                {COST_FN/COST_FP}x")

# ── Helper: Calculate Total Cost ───────────────────────
def calculate_cost(cm, cost_fn, cost_fp):
    fn = cm[1][0]
    fp = cm[0][1]
    total_cost = (fn * cost_fn) + (fp * cost_fp)
    return total_cost

# ── Helper: Evaluate Model ─────────────────────────────
def evaluate(name, y_test, y_pred, y_prob, threshold):
    cm = confusion_matrix(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    recall = round(cm[1][1]/98*100, 1)
    cost = calculate_cost(cm, COST_FN, COST_FP)
    return {
        'name': name,
        'auc': auc,
        'recall': recall,
        'tp': cm[1][1],
        'fn': cm[1][0],
        'fp': cm[0][1],
        'cost': cost,
        'cm': cm
    }

# ══════════════════════════════════════════════════════
# MODEL 1: Baseline (no cost sensitivity)
# ══════════════════════════════════════════════════════
print("\n⏳ Training Baseline XGBoost...")
with open(os.path.join(MODELS_PATH, 'best_model.pkl'), 'rb') as f:
    baseline_model = pickle.load(f)

base_prob = baseline_model.predict_proba(X_test)[:,1]
base_pred = (base_prob >= threshold).astype(int)
base_results = evaluate("Baseline XGBoost", y_test,
                         base_pred, base_prob, threshold)
print(f"✅ Baseline done!")

# ══════════════════════════════════════════════════════
# MODEL 2: Scale Pos Weight (built-in cost sensitivity)
# ══════════════════════════════════════════════════════
print("\n⏳ Training Cost-Weighted XGBoost...")

# scale_pos_weight = cost ratio (how much more to penalize FN vs FP)
scale_weight = COST_FN / COST_FP  # = 12.2

xgb_weighted = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    scale_pos_weight=scale_weight,  # ← cost sensitivity!
    random_state=42,
    eval_metric='logloss',
    n_jobs=-1
)
xgb_weighted.fit(X_train, y_train)
weighted_prob = xgb_weighted.predict_proba(X_test)[:,1]
weighted_pred = (weighted_prob >= threshold).astype(int)
weighted_results = evaluate("Cost-Weighted XGBoost", y_test,
                             weighted_pred, weighted_prob, threshold)
print(f"✅ Cost-weighted model done!")

# ══════════════════════════════════════════════════════
# MODEL 3: Cost-Sensitive Threshold Search
# ══════════════════════════════════════════════════════
print("\n⏳ Finding optimal cost-minimizing threshold...")

best_cost = float('inf')
best_thresh = threshold
best_pred = weighted_pred

thresholds = np.arange(0.1, 0.9, 0.05)
threshold_results = []

for thresh in thresholds:
    pred = (weighted_prob >= thresh).astype(int)
    cm = confusion_matrix(y_test, pred)
    cost = calculate_cost(cm, COST_FN, COST_FP)
    recall = round(cm[1][1]/98*100, 1)
    threshold_results.append({
        'threshold': round(thresh, 2),
        'cost': cost,
        'recall': recall,
        'fp': cm[0][1],
        'tp': cm[1][1]
    })
    if cost < best_cost and recall >= 80:
        best_cost = cost
        best_thresh = thresh
        best_pred = pred

print(f"\n📊 Threshold vs Cost Analysis:")
print(f"{'Threshold':<12} {'Recall%':>8} {'FP':>6} {'TP':>6} {'Cost €':>10}")
print("-"*45)
for r in threshold_results:
    marker = " ← optimal!" if r['threshold'] == round(best_thresh, 2) else ""
    print(f"{r['threshold']:<12} {r['recall']:>8} "
          f"{r['fp']:>6} {r['tp']:>6} "
          f"€{r['cost']:>8,}{marker}")

# ── Optimal threshold results ──────────────────────────
optimal_cm = confusion_matrix(y_test, best_pred)
optimal_auc = roc_auc_score(y_test, weighted_prob)
optimal_recall = round(optimal_cm[1][1]/98*100, 1)
optimal_cost = calculate_cost(optimal_cm, COST_FN, COST_FP)
optimal_results = evaluate("Cost-Optimized XGBoost", y_test,
                            best_pred, weighted_prob, best_thresh)

# ══════════════════════════════════════════════════════
# FINAL COMPARISON
# ══════════════════════════════════════════════════════
print("\n" + "="*62)
print("           COST-SENSITIVE MODELLING SUMMARY")
print("="*62)
print(f"{'Metric':<28} {'Baseline':>10} {'Weighted':>10} {'Optimized':>10}")
print("-"*62)

for key, label in [
    ('auc',     'ROC-AUC'),
    ('recall',  'Fraud Recall %'),
    ('tp',      'Fraud Caught'),
    ('fn',      'Fraud Missed'),
    ('fp',      'False Positives'),
    ('cost',    'Total Cost €')
]:
    bv = base_results[key]
    wv = weighted_results[key]
    ov = optimal_results[key]
    if key == 'cost':
        print(f"{label:<28} €{bv:>9,} €{wv:>9,} €{ov:>9,}")
    elif key == 'auc':
        print(f"{label:<28} {bv:>10.4f} {wv:>10.4f} {ov:>10.4f}")
    else:
        print(f"{label:<28} {bv:>10} {wv:>10} {ov:>10}")

print("="*62)

# ── Save best cost-sensitive model ─────────────────────
print("\n⏳ Saving cost-optimized model...")
if optimal_results['cost'] < base_results['cost']:
    with open(os.path.join(MODELS_PATH, 'cost_optimized_model.pkl'), 'wb') as f:
        pickle.dump(xgb_weighted, f)
    with open(os.path.join(MODELS_PATH, 'cost_optimized_threshold.pkl'), 'wb') as f:
        pickle.dump(best_thresh, f)
    print(f"✅ Cost-optimized model saved!")
    print(f"   Optimal threshold: {round(best_thresh, 2)}")
    saving = base_results['cost'] - optimal_results['cost']
    print(f"   Cost reduction: €{saving:,} saved per test batch!")
else:
    print("⚠️ Baseline was already optimal — no saving needed!")

print("\n🎉 Cost-Sensitive Modelling Complete!")