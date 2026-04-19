# 🔐 UPI Fraud Detection System

A full-stack Machine Learning project for real-time UPI (Unified Payments Interface) transaction fraud detection, featuring a trained ML pipeline, REST API, and an interactive web dashboard.

---

## 📸 Features

- **ML Pipeline** — Trains XGBoost, Random Forest, Gradient Boosting, and LightGBM; auto-selects best model
- **Synthetic Dataset** — Generates 50,000 realistic UPI transactions with engineered fraud patterns
- **Real-time Scoring** — Sub-millisecond fraud probability scoring per transaction
- **Risk Levels** — LOW / MEDIUM / HIGH / CRITICAL classification with human-readable risk factors
- **Web Dashboard** — Full-featured Flask frontend with live analysis, history, and model metrics
- **Batch API** — `/api/batch-predict` endpoint for bulk transaction scoring
- **Feature Importance** — Visual breakdown of top fraud signal contributors

---

## 📁 Project Structure

```
upi_fraud_detection/
├── app.py                  # Flask web application
├── run.py                  # Master setup & run script
├── requirements.txt        # Python dependencies
├── README.md
│
├── src/
│   ├── generate_data.py    # Synthetic UPI dataset generator
│   ├── train_model.py      # ML training pipeline (multi-model)
│   └── predict.py          # FraudDetector inference class
│
├── data/
│   └── upi_transactions.csv   # Generated dataset (auto-created)
│
├── models/
│   ├── best_model.pkl      # Serialized best model (auto-created)
│   ├── encoders.pkl        # Label encoders (auto-created)
│   └── metadata.json       # Model metrics & feature importance
│
└── templates/
    └── index.html          # Web dashboard
```

---

## 🚀 Quick Start

### 1. Prerequisites
- Python 3.8+
- pip

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. One-Command Setup & Run
```bash
python run.py
```
This will:
1. Install all dependencies
2. Generate the synthetic dataset (50,000 transactions)
3. Train all ML models and save the best one
4. Start the Flask web server at `http://localhost:5000`

---

## 🛠️ Manual Step-by-Step

### Generate Dataset
```bash
python src/generate_data.py
```
Generates `data/upi_transactions.csv` with 50,000 labeled transactions.

### Train Models
```bash
python src/train_model.py
```
Trains XGBoost, Random Forest, Gradient Boosting (+ LightGBM if installed), saves best model artifacts.

### Start Web App
```bash
python app.py
```
Visit `http://localhost:5000`

### Test Predictions (Python)
```python
from src.predict import FraudDetector

detector = FraudDetector()

transaction = {
    'amount': 95000.0, 'hour': 3, 'day_of_week': 6,
    'is_weekend': 1, 'is_late_night': 1,
    'app_used': 'BHIM', 'sender_bank': 'SBI', 'receiver_bank': 'Kotak',
    'merchant_category': 'P2P',
    'sender_account_age_days': 3, 'receiver_account_age_days': 1,
    'txn_count_last_1hr': 7, 'txn_count_last_24hr': 22,
    'avg_txn_amount_30d': 600.0, 'amount_deviation_ratio': 140.0,
    'device_changed': 1, 'new_receiver': 1, 'location_mismatch': 1,
    'vpn_detected': 1, 'failed_attempts_before': 4,
    'velocity_score': 92.0, 'cross_bank': 1, 'same_city': 0
}

result = detector.predict(transaction)
print(result)
# {
#   "is_fraud": true,
#   "fraud_probability": 94.3,
#   "risk_level": "CRITICAL",
#   "risk_factors": [...],
#   "recommendation": "BLOCK TRANSACTION..."
# }
```

---

## 🌐 API Reference

### POST `/predict`
Analyze a single transaction.
```json
Request:
{
  "amount": 500.0,
  "hour": 14,
  "app_used": "PhonePe",
  ...
}

Response:
{
  "is_fraud": false,
  "fraud_probability": 8.2,
  "risk_level": "LOW",
  "risk_factors": [],
  "recommendation": "Transaction appears safe. Proceed normally."
}
```

### POST `/api/batch-predict`
Analyze multiple transactions (up to 100).
```json
Request:
{
  "transactions": [{...}, {...}]
}

Response:
{
  "results": [...],
  "summary": {
    "total": 3,
    "flagged": 1,
    "safe": 2,
    "risk_distribution": {"LOW": 2, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 1}
  }
}
```

### GET `/api/model-info`
Returns model performance metrics and feature importances.

---

## 📊 Feature Engineering

| Feature | Description |
|---------|-------------|
| `amount` | Transaction amount (₹) |
| `hour` | Hour of transaction (0–23) |
| `is_late_night` | Transaction between 11 PM – 5 AM |
| `is_weekend` | Weekend transaction |
| `sender_account_age_days` | How old is sender's UPI account |
| `receiver_account_age_days` | How old is receiver's account |
| `txn_count_last_1hr` | Transactions by sender in last hour |
| `txn_count_last_24hr` | Transactions by sender in last 24h |
| `amount_deviation_ratio` | How much this deviates from avg spend |
| `device_changed` | Device fingerprint changed recently |
| `location_mismatch` | IP location ≠ registered location |
| `vpn_detected` | VPN/proxy usage |
| `new_receiver` | First-time transaction with this receiver |
| `failed_attempts_before` | Failed PIN/OTP attempts |
| `velocity_score` | Composite velocity risk score |
| `cross_bank` | Sender and receiver on different banks |

---

## 🤖 ML Models Used

| Model | Description |
|-------|-------------|
| **XGBoost** | Gradient boosting with scale_pos_weight for imbalanced data |
| **Random Forest** | Ensemble of decision trees with class balancing |
| **Gradient Boosting** | sklearn GBM with subsampling |
| **LightGBM** | Fast gradient boosting (if installed) |

Best model is auto-selected by **ROC-AUC** on test set.

---

## 📈 Expected Model Performance

| Metric | Typical Value |
|--------|--------------|
| ROC-AUC | 0.96 – 0.99 |
| F1 Score | 0.75 – 0.88 |
| Avg Precision | 0.78 – 0.92 |

> Note: Performance may vary slightly due to synthetic data randomness.

---

## 🔒 Risk Levels

| Level | Probability | Action |
|-------|-------------|--------|
| 🟢 LOW | < 30% | Proceed normally |
| 🟡 MEDIUM | 30–60% | Suggest 2FA |
| 🔴 HIGH | 60–80% | Manual review + OTP |
| ⛔ CRITICAL | > 80% | Block transaction |

---

## 📝 License

MIT License — free to use, modify, and distribute.

---

## 🙋 Support

For issues or questions, open a GitHub issue or contact the maintainer.
