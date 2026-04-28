import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import os
import pickle

# ── Paths ──────────────────────────────────────────────
BASE = r'C:\Users\user\.vscode\bank-fraud-detection'
DATA_PATH = os.path.join(BASE, 'data', 'creditcard.csv')
PROCESSED_PATH = os.path.join(BASE, 'data', 'processed')
os.makedirs(PROCESSED_PATH, exist_ok=True)

# ── Load Data ──────────────────────────────────────────
print("⏳ Loading data...")
df = pd.read_csv(DATA_PATH)
print(f"✅ Data loaded! Shape: {df.shape}")

# ── Scale Amount and Time ──────────────────────────────
print("\n⏳ Scaling Amount and Time...")
scaler = StandardScaler()
df['Amount_Scaled'] = scaler.fit_transform(df[['Amount']])
df['Time_Scaled'] = scaler.fit_transform(df[['Time']])
df = df.drop(['Amount', 'Time'], axis=1)
print(f"✅ Scaling done! New shape: {df.shape}")

# ── Save scaler for later use in deployment ────────────
scaler_path = os.path.join(BASE, 'models', 'scaler.pkl')
with open(scaler_path, 'wb') as f:
    pickle.dump(scaler, f)
print(f"✅ Scaler saved to models/scaler.pkl")

# ── Split Features and Target ──────────────────────────
print("\n⏳ Splitting features and target...")
X = df.drop('Class', axis=1)
y = df['Class']
print(f"✅ X shape: {X.shape}")
print(f"✅ y shape: {y.shape}")
print(f"✅ Fraud cases: {y.sum()}")

# ── Train/Test Split ───────────────────────────────────
print("\n⏳ Splitting into train/test sets...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print(f"✅ Train size: {X_train.shape}")
print(f"✅ Test size: {X_test.shape}")
print(f"✅ Fraud in train: {y_train.sum()}")
print(f"✅ Fraud in test: {y_test.sum()}")

# ── Apply SMOTE ────────────────────────────────────────
print("\n⏳ Applying SMOTE... (may take 1-2 mins)")
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
print(f"✅ SMOTE done!")
print(f"\n  Before SMOTE:")
print(f"    Legit: {sum(y_train==0):,} | Fraud: {sum(y_train==1):,}")
print(f"\n  After SMOTE:")
print(f"    Legit: {sum(y_train_smote==0):,} | Fraud: {sum(y_train_smote==1):,}")

# ── Save Processed Data ────────────────────────────────
print("\n⏳ Saving processed data...")

# Save all splits as CSV
X_train.to_csv(os.path.join(PROCESSED_PATH, 'X_train.csv'), index=False)
X_test.to_csv(os.path.join(PROCESSED_PATH, 'X_test.csv'), index=False)
y_train.to_csv(os.path.join(PROCESSED_PATH, 'y_train.csv'), index=False)
y_test.to_csv(os.path.join(PROCESSED_PATH, 'y_test.csv'), index=False)

# Save SMOTE data as CSV
X_train_smote.to_csv(os.path.join(PROCESSED_PATH, 'X_train_smote.csv'), index=False)
y_train_smote.to_csv(os.path.join(PROCESSED_PATH, 'y_train_smote.csv'), index=False)

print("✅ All files saved to data/processed/:")
print("   - X_train.csv")
print("   - X_test.csv")
print("   - y_train.csv")
print("   - y_test.csv")
print("   - X_train_smote.csv")
print("   - y_train_smote.csv")

print("\n🎉 Preprocessing Complete!")
print("\n📊 Final Summary:")
print(f"  Total samples: {df.shape[0]:,}")
print(f"  Features: {X.shape[1]}")
print(f"  Train set: {X_train.shape[0]:,} rows")
print(f"  Test set: {X_test.shape[0]:,} rows")
print(f"  SMOTE train set: {X_train_smote.shape[0]:,} rows")