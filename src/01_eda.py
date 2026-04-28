import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ── Paths ──────────────────────────────────────────────
BASE = r'C:\Users\user\.vscode\bank-fraud-detection'
DATA_PATH = os.path.join(BASE, 'data', 'creditcard.csv')
PLOTS_PATH = os.path.join(BASE, 'data', 'plots')
os.makedirs(PLOTS_PATH, exist_ok=True)

# ── Load Data ──────────────────────────────────────────
print("Loading data...")
df = pd.read_csv(DATA_PATH)
print(f"✅ Shape: {df.shape}")

# ── Basic Info ─────────────────────────────────────────
print("\n📋 Basic Info:")
print(f"  Rows: {df.shape[0]:,}")
print(f"  Columns: {df.shape[1]}")
print(f"  Missing values: {df.isnull().sum().sum()}")
print(f"  Memory usage: {df.memory_usage().sum() / 1e6:.1f} MB")

# ── Class Distribution ─────────────────────────────────
print("\n📊 Class Distribution:")
print(df['Class'].value_counts())
fraud_pct = round(df['Class'].value_counts()[1] / len(df) * 100, 4)
print(f"  Fraud percentage: {fraud_pct}%")

# ── Amount Statistics ──────────────────────────────────
print("\n💰 Amount Statistics:")
print("Legit:")
print(df[df['Class']==0]['Amount'].describe())
print("\nFraud:")
print(df[df['Class']==1]['Amount'].describe())

# ── Plot 1: Class Distribution ─────────────────────────
plt.figure(figsize=(6,4))
sns.countplot(x='Class', data=df, palette=['steelblue','red'])
plt.title('Fraud vs Legit Transactions')
plt.xticks([0,1], ['Legit (0)', 'Fraud (1)'])
plt.ylabel('Count')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_PATH, '01_class_distribution.png'))
plt.close()
print("\n✅ Plot 1 saved: 01_class_distribution.png")

# ── Plot 2: Amount Distribution ────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14,5))
axes[0].hist(df[df['Class']==0]['Amount'], bins=50, 
             color='steelblue', edgecolor='black')
axes[0].set_title('Legit Transaction Amounts')
axes[0].set_xlabel('Amount (€)')
axes[0].set_xlim(0, 500)
axes[1].hist(df[df['Class']==1]['Amount'], bins=50, 
             color='red', edgecolor='black')
axes[1].set_title('Fraud Transaction Amounts')
axes[1].set_xlabel('Amount (€)')
axes[1].set_xlim(0, 500)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_PATH, '02_amount_distribution.png'))
plt.close()
print("✅ Plot 2 saved: 02_amount_distribution.png")

# ── Plot 3: Time Distribution ──────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14,5))
axes[0].hist(df[df['Class']==0]['Time'], bins=50, 
             color='steelblue', edgecolor='black')
axes[0].set_title('Legit Transactions Over Time')
axes[0].set_xlabel('Time (seconds)')
axes[1].hist(df[df['Class']==1]['Time'], bins=50, 
             color='red', edgecolor='black')
axes[1].set_title('Fraud Transactions Over Time')
axes[1].set_xlabel('Time (seconds)')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_PATH, '03_time_distribution.png'))
plt.close()
print("✅ Plot 3 saved: 03_time_distribution.png")

# ── Plot 4: Correlation with Fraud ─────────────────────
correlation = df.corr()['Class'].drop('Class').sort_values()
plt.figure(figsize=(10,8))
correlation.plot(kind='barh', 
                 color=['red' if x < 0 else 'steelblue' for x in correlation])
plt.title('Feature Correlation with Fraud')
plt.xlabel('Correlation')
plt.axvline(x=0, color='black', linewidth=0.5)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_PATH, '04_correlation.png'))
plt.close()
print("✅ Plot 4 saved: 04_correlation.png")

# ── Plot 5: Box plot ───────────────────────────────────
plt.figure(figsize=(8,5))
sns.boxplot(x='Class', y='Amount', data=df, palette=['steelblue','red'])
plt.xticks([0,1], ['Legit', 'Fraud'])
plt.title('Transaction Amount: Fraud vs Legit')
plt.ylim(0, 500)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_PATH, '05_boxplot.png'))
plt.close()
print("✅ Plot 5 saved: 05_boxplot.png")

print("\n🎉 EDA Complete! All plots saved to data/plots/")