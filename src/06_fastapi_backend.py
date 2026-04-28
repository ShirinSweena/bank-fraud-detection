from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import pickle
import os
import time
import warnings
warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────
BASE = r'C:\Users\user\.vscode\bank-fraud-detection'
MODELS_PATH = os.path.join(BASE, 'models')

# ── Load Model and Threshold ───────────────────────────
print("⏳ Loading model and threshold...")
with open(os.path.join(MODELS_PATH, 'best_model.pkl'), 'rb') as f:
    model = pickle.load(f)
with open(os.path.join(MODELS_PATH, 'best_threshold.pkl'), 'rb') as f:
    threshold = pickle.load(f)
print(f"✅ Model loaded! Threshold: {threshold}")

# ── FastAPI App ────────────────────────────────────────
app = FastAPI(
    title="🏦 Bank Fraud Detection API",
    description="Real-time fraud detection using XGBoost + SMOTE",
    version="1.0.0"
)

# Allow Streamlit to talk to FastAPI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# ── Input Schema ───────────────────────────────────────
class Transaction(BaseModel):
    V1: float = Field(default=0.0)
    V2: float = Field(default=0.0)
    V3: float = Field(default=0.0)
    V4: float = Field(default=0.0)
    V5: float = Field(default=0.0)
    V6: float = Field(default=0.0)
    V7: float = Field(default=0.0)
    V8: float = Field(default=0.0)
    V9: float = Field(default=0.0)
    V10: float = Field(default=0.0)
    V11: float = Field(default=0.0)
    V12: float = Field(default=0.0)
    V13: float = Field(default=0.0)
    V14: float = Field(default=0.0)
    V15: float = Field(default=0.0)
    V16: float = Field(default=0.0)
    V17: float = Field(default=0.0)
    V18: float = Field(default=0.0)
    V19: float = Field(default=0.0)
    V20: float = Field(default=0.0)
    V21: float = Field(default=0.0)
    V22: float = Field(default=0.0)
    V23: float = Field(default=0.0)
    V24: float = Field(default=0.0)
    V25: float = Field(default=0.0)
    V26: float = Field(default=0.0)
    V27: float = Field(default=0.0)
    V28: float = Field(default=0.0)
    Amount_Scaled: float = Field(default=0.0)
    Time_Scaled: float = Field(default=0.0)

    class Config:
        json_schema_extra = {
            "example": {
                "V1": -1.35, "V2": -0.07, "V3": 2.53,
                "V4": 1.37, "V5": -0.33, "V6": 0.46,
                "V7": 0.23, "V8": 0.09, "V9": 0.36,
                "V10": 0.09, "V11": -0.55, "V12": -0.61,
                "V13": -0.99, "V14": -0.31, "V15": 1.46,
                "V16": -0.47, "V17": 0.20, "V18": 0.02,
                "V19": 0.40, "V20": 0.25, "V21": -0.01,
                "V22": 0.27, "V23": -0.11, "V24": 0.06,
                "V25": 0.12, "V26": -0.18, "V27": 0.13,
                "V28": -0.02, "Amount_Scaled": 0.24,
                "Time_Scaled": -1.99
            }
        }

# ── Batch Input Schema ─────────────────────────────────
class BatchTransactions(BaseModel):
    transactions: list[Transaction]

# ══════════════════════════════════════════════════════
# ROUTES
# ══════════════════════════════════════════════════════

# ── Health Check ───────────────────────────────────────
@app.get("/")
def root():
    return {
        "message": "🏦 Bank Fraud Detection API is running!",
        "version": "1.0.0",
        "status": "healthy",
        "model": "XGBoost + SMOTE",
        "threshold": threshold
    }

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "threshold": threshold
    }

# ── Single Transaction Prediction ──────────────────────
@app.post("/predict")
def predict(transaction: Transaction):
    try:
        start_time = time.time()

        # Convert to DataFrame
        input_data = pd.DataFrame([transaction.dict()])

        # Predict
        fraud_prob = float(model.predict_proba(input_data)[:, 1][0])
        is_fraud = fraud_prob >= threshold

        # Calculate latency
        latency_ms = round((time.time() - start_time) * 1000, 2)

        return {
            "status": "success",
            "prediction": {
                "is_fraud": bool(is_fraud),
                "fraud_probability": round(fraud_prob * 100, 2),
                "risk_level": (
                    "HIGH" if fraud_prob >= 0.7 else
                    "MEDIUM" if fraud_prob >= 0.4 else
                    "LOW"
                ),
                "decision": "BLOCK" if is_fraud else "APPROVE",
                "threshold_used": threshold
            },
            "action": (
                "🚨 Block transaction and alert customer"
                if is_fraud else
                "✅ Approve transaction"
            ),
            "latency_ms": latency_ms
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ── Batch Prediction ───────────────────────────────────
@app.post("/predict/batch")
def predict_batch(batch: BatchTransactions):
    try:
        start_time = time.time()

        if len(batch.transactions) > 1000:
            raise HTTPException(
                status_code=400,
                detail="Max 1000 transactions per batch"
            )

        # Convert to DataFrame
        input_data = pd.DataFrame(
            [t.dict() for t in batch.transactions]
        )

        # Predict all at once
        fraud_probs = model.predict_proba(input_data)[:, 1]
        predictions = (fraud_probs >= threshold).astype(int)

        # Build results
        results = []
        for i, (prob, pred) in enumerate(zip(fraud_probs, predictions)):
            results.append({
                "transaction_index": i,
                "is_fraud": bool(pred),
                "fraud_probability": round(float(prob) * 100, 2),
                "risk_level": (
                    "HIGH" if prob >= 0.7 else
                    "MEDIUM" if prob >= 0.4 else
                    "LOW"
                ),
                "decision": "BLOCK" if pred else "APPROVE"
            })

        latency_ms = round((time.time() - start_time) * 1000, 2)
        fraud_count = int(predictions.sum())

        return {
            "status": "success",
            "summary": {
                "total_transactions": len(batch.transactions),
                "fraud_detected": fraud_count,
                "legitimate": len(batch.transactions) - fraud_count,
                "fraud_rate": round(fraud_count /
                                    len(batch.transactions) * 100, 2),
                "latency_ms": latency_ms
            },
            "results": results
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ── Model Info ─────────────────────────────────────────
@app.get("/model/info")
def model_info():
    return {
        "model_type": "XGBoost + SMOTE",
        "threshold": threshold,
        "performance": {
            "roc_auc": 0.9807,
            "fraud_recall": "86.7%",
            "false_positives": 22,
            "fraud_caught": "85/98"
        },
        "features": 30,
        "training_size": 454902
    }

# ── Run Server ─────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=False
    )