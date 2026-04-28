import pandas as pd
import numpy as np
from scipy import stats
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────
BASE = r'C:\Users\user\.vscode\bank-fraud-detection'
PROCESSED_PATH = os.path.join(BASE, 'data', 'processed')
MODELS_PATH = os.path.join(BASE, 'models')
REPORTS_PATH = os.path.join(BASE, 'data', 'reports')
os.makedirs(REPORTS_PATH, exist_ok=True)

# ── Load Data ──────────────────────────────────────────
print("⏳ Loading data...")
X_train = pd.read_csv(os.path.join(PROCESSED_PATH, 'X_train.csv'))
y_train = pd.read_csv(os.path.join(PROCESSED_PATH, 'y_train.csv')).squeeze()
X_test  = pd.read_csv(os.path.join(PROCESSED_PATH, 'X_test.csv'))
y_test  = pd.read_csv(os.path.join(PROCESSED_PATH, 'y_test.csv')).squeeze()

with open(os.path.join(MODELS_PATH, 'best_model.pkl'), 'rb') as f:
    model = pickle.load(f)
with open(os.path.join(MODELS_PATH, 'best_threshold.pkl'), 'rb') as f:
    threshold = pickle.load(f)
print("✅ Data and model loaded!")

# ── Sample for speed ───────────────────────────────────
ref = X_train.sample(n=5000, random_state=42).reset_index(drop=True)
cur = X_test.sample(n=min(5000, len(X_test)),
                    random_state=42).reset_index(drop=True)

# ══════════════════════════════════════════════════════
# DRIFT DETECTION using KS Test
# ══════════════════════════════════════════════════════
print("\n⏳ Running drift detection on all features...")

# KS Test: compares distribution of each feature
# p-value < 0.05 = distributions are different = DRIFT!
DRIFT_THRESHOLD = 0.05
drift_results = []

for col in ref.columns:
    ks_stat, p_value = stats.ks_2samp(ref[col], cur[col])
    is_drifted = p_value < DRIFT_THRESHOLD
    drift_results.append({
        'feature': col,
        'ks_statistic': round(ks_stat, 4),
        'p_value': round(p_value, 4),
        'drifted': is_drifted,
        'ref_mean': round(ref[col].mean(), 4),
        'cur_mean': round(cur[col].mean(), 4),
        'ref_std': round(ref[col].std(), 4),
        'cur_std': round(cur[col].std(), 4),
    })

drift_df = pd.DataFrame(drift_results).sort_values(
    'ks_statistic', ascending=False)

drifted = drift_df[drift_df['drifted']==True]
stable  = drift_df[drift_df['drifted']==False]

print(f"\n📊 Drift Detection Results:")
print(f"   Total features:   {len(drift_df)}")
print(f"   Drifted:          {len(drifted)} ⚠️")
print(f"   Stable:           {len(stable)} ✅")

print(f"\n⚠️  Drifted Features:")
print(f"{'Feature':<18} {'KS Stat':>8} {'p-value':>8} "
      f"{'Ref Mean':>10} {'Cur Mean':>10}")
print("-"*56)
for _, row in drifted.iterrows():
    print(f"{row['feature']:<18} {row['ks_statistic']:>8} "
          f"{row['p_value']:>8} {row['ref_mean']:>10} "
          f"{row['cur_mean']:>10}")

# ══════════════════════════════════════════════════════
# SIMULATE FUTURE DRIFT
# ══════════════════════════════════════════════════════
print("\n⏳ Simulating future data drift...")
drifted_data = X_test.copy()
drifted_data['V14'] = drifted_data['V14'] * 1.5 + \
    np.random.normal(0, 0.5, len(drifted_data))
drifted_data['V17'] = drifted_data['V17'] * 1.3 + \
    np.random.normal(0, 0.3, len(drifted_data))
drifted_data['Amount_Scaled'] = drifted_data['Amount_Scaled'] + \
    np.random.normal(2, 1, len(drifted_data))

# Predictions on drifted data
original_probs  = model.predict_proba(X_test)[:,1]
drifted_probs   = model.predict_proba(drifted_data)[:,1]
original_preds  = (original_probs >= threshold).astype(int)
drifted_preds   = (drifted_probs  >= threshold).astype(int)
original_rate   = round(original_preds.mean() * 100, 2)
drifted_rate    = round(drifted_preds.mean()  * 100, 2)
change          = round(drifted_rate - original_rate, 2)

print(f"\n📊 Drift Impact on Predictions:")
print(f"   Original fraud rate:  {original_rate}%")
print(f"   Drifted fraud rate:   {drifted_rate}%")
print(f"   Change:               {'+' if change>0 else ''}{change}%")
if abs(change) > 1:
    print("   ⚠️  Significant drift! Retraining recommended.")
else:
    print("   ✅ Drift within acceptable range.")

# ══════════════════════════════════════════════════════
# GENERATE HTML REPORT
# ══════════════════════════════════════════════════════
print("\n⏳ Generating HTML drift report...")

rows = ""
for _, row in drift_df.iterrows():
    status  = "⚠️ DRIFTED" if row['drifted'] else "✅ Stable"
    bgcolor = "#fff3cd" if row['drifted'] else "#d4edda"
    color   = "#856404" if row['drifted'] else "#155724"
    rows += f"""
    <tr style="background:{bgcolor}">
      <td><b>{row['feature']}</b></td>
      <td>{row['ks_statistic']}</td>
      <td>{row['p_value']}</td>
      <td>{row['ref_mean']}</td>
      <td>{row['cur_mean']}</td>
      <td>{row['ref_std']}</td>
      <td>{row['cur_std']}</td>
      <td style="color:{color};font-weight:bold">{status}</td>
    </tr>"""

html = f"""<!DOCTYPE html>
<html>
<head>
  <title>Fraud Detection — Drift Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 40px;
            background: #f8f9fa; }}
    h1 {{ color: #2c3e50; }}
    h2 {{ color: #495057; border-bottom: 2px solid #dee2e6;
          padding-bottom: 8px; }}
    .summary {{ display: flex; gap: 20px; margin: 20px 0; }}
    .card {{ background: white; border-radius: 8px;
             padding: 20px 30px; text-align: center;
             box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
    .card h3 {{ margin: 0; font-size: 2em; }}
    .card p {{ margin: 5px 0 0; color: #6c757d; }}
    .green {{ color: #28a745; }}
    .red   {{ color: #dc3545; }}
    .amber {{ color: #ffc107; }}
    table {{ width: 100%; border-collapse: collapse;
             background: white; border-radius: 8px;
             overflow: hidden;
             box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
    th {{ background: #343a40; color: white; padding: 12px;
          text-align: left; }}
    td {{ padding: 10px 12px; border-bottom:
          1px solid #dee2e6; }}
    .alert {{ background: #fff3cd; border: 1px solid #ffc107;
              border-radius: 8px; padding: 15px 20px;
              margin: 15px 0; color: #856404; }}
    .success {{ background: #d4edda; border: 1px solid #28a745;
                border-radius: 8px; padding: 15px 20px;
                margin: 15px 0; color: #155724; }}
  </style>
</head>
<body>
  <h1>🏦 Bank Fraud Detection — Drift Report</h1>
  <p>Generated automatically by the drift detection system.</p>

  <h2>📊 Summary</h2>
  <div class="summary">
    <div class="card">
      <h3>{len(drift_df)}</h3>
      <p>Total Features</p>
    </div>
    <div class="card">
      <h3 class="red">{len(drifted)}</h3>
      <p>Drifted Features</p>
    </div>
    <div class="card">
      <h3 class="green">{len(stable)}</h3>
      <p>Stable Features</p>
    </div>
    <div class="card">
      <h3 class="amber">{original_rate}%</h3>
      <p>Original Fraud Rate</p>
    </div>
    <div class="card">
      <h3 class="red">{drifted_rate}%</h3>
      <p>Drifted Fraud Rate</p>
    </div>
  </div>

  {'<div class="alert">⚠️ <b>Drift Detected!</b> Model retraining recommended.</div>'
    if len(drifted) > 5 else
   '<div class="success">✅ <b>No significant drift.</b> Model is stable.</div>'}

  <h2>🔍 Feature Drift Analysis</h2>
  <table>
    <tr>
      <th>Feature</th>
      <th>KS Statistic</th>
      <th>P-Value</th>
      <th>Ref Mean</th>
      <th>Current Mean</th>
      <th>Ref Std</th>
      <th>Current Std</th>
      <th>Status</th>
    </tr>
    {rows}
  </table>

  <h2>⚡ Simulated Future Drift</h2>
  <table>
    <tr><th>Metric</th><th>Value</th></tr>
    <tr><td>Original Fraud Rate</td>
        <td>{original_rate}%</td></tr>
    <tr><td>Drifted Fraud Rate</td>
        <td>{drifted_rate}%</td></tr>
    <tr><td>Change</td>
        <td>{'+' if change>0 else ''}{change}%</td></tr>
    <tr><td>Recommendation</td>
        <td>{'⚠️ Retrain model!' if abs(change)>1
             else '✅ Model stable'}</td></tr>
  </table>

  <br>
  <p style="color:#6c757d; font-size:0.9em;">
    Generated by Bank Fraud Detection System v1.0
  </p>
</body>
</html>"""

report_path = os.path.join(REPORTS_PATH, 'drift_report.html')
with open(report_path, 'w', encoding='utf-8') as f:
    f.write(html)
print(f"✅ HTML report saved: data/reports/drift_report.html")

# ── Save drift results CSV ─────────────────────────────
csv_path = os.path.join(REPORTS_PATH, 'drift_results.csv')
drift_df.to_csv(csv_path, index=False)
print(f"✅ Drift results saved: data/reports/drift_results.csv")

# ══════════════════════════════════════════════════════
# FINAL SUMMARY
# ══════════════════════════════════════════════════════
print("\n" + "="*50)
print("        DRIFT DETECTION SUMMARY")
print("="*50)
print(f"  Total features checked:  {len(drift_df)}")
print(f"  Drifted features:        {len(drifted)}")
print(f"  Stable features:         {len(stable)}")
print(f"  Original fraud rate:     {original_rate}%")
print(f"  Simulated drift rate:    {drifted_rate}%")
print(f"  Recommendation:          "
      f"{'⚠️ Retrain!' if abs(change)>1 else '✅ Stable'}")
print("="*50)
print("\n💡 Open data/reports/drift_report.html in")
print("   your browser for the full visual report!")
print("\n🎉 Drift Detection Complete!")