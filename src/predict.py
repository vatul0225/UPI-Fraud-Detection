"""
UPI Fraud Detection - Prediction Module (with UPI ID validation)
"""

import numpy as np
import json
import joblib
import os
import sys

# Windows-safe: use abspath so __file__ always resolves correctly
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from upi_validator import validate_upi_id, upi_risk_to_score_boost

MODELS_DIR = os.path.normpath(os.path.join(_SRC_DIR, '..', 'models'))


class FraudDetector:
    def __init__(self):
        self.model = None
        self.encoders = None
        self.metadata = None
        self.feature_cols = None
        self._load_artifacts()

    def _load_artifacts(self):
        model_path = os.path.join(MODELS_DIR, 'best_model.pkl')
        enc_path   = os.path.join(MODELS_DIR, 'encoders.pkl')
        meta_path  = os.path.join(MODELS_DIR, 'metadata.json')
        if not os.path.exists(model_path):
            raise FileNotFoundError("Model not found. Run 'python src/train_model.py' first.")
        self.model    = joblib.load(model_path)
        self.encoders = joblib.load(enc_path)
        with open(meta_path) as f:
            self.metadata = json.load(f)
        self.feature_cols = self.metadata['feature_cols']

    def _encode_features(self, txn: dict) -> np.ndarray:
        cat_cols = ['app_used', 'sender_bank', 'receiver_bank', 'merchant_category']
        for col in cat_cols:
            val = txn.get(col, 'Unknown')
            le  = self.encoders[col]
            txn[col + '_enc'] = int(le.transform([val])[0]) if val in le.classes_ else 0
        features = [txn.get(col, 0) for col in self.feature_cols]
        return np.array(features, dtype=np.float64).reshape(1, -1)

    def predict(self, txn: dict) -> dict:
        X     = self._encode_features(txn.copy())
        proba = float(self.model.predict_proba(X)[0][1])

        sender_upi_result   = None
        receiver_upi_result = None
        upi_boost           = 0.0

        sender_upi   = txn.get('sender_upi_id', '').strip()
        receiver_upi = txn.get('receiver_upi_id', '').strip()

        if sender_upi:
            sender_upi_result = validate_upi_id(sender_upi)
            upi_boost += upi_risk_to_score_boost(sender_upi_result) * 0.4

        if receiver_upi:
            receiver_upi_result = validate_upi_id(receiver_upi)
            upi_boost += upi_risk_to_score_boost(receiver_upi_result) * 0.6

        combined_proba = min(proba + upi_boost, 1.0)
        pred           = int(combined_proba >= 0.5)

        if combined_proba < 0.3:
            risk_level = 'LOW'
        elif combined_proba < 0.6:
            risk_level = 'MEDIUM'
        elif combined_proba < 0.8:
            risk_level = 'HIGH'
        else:
            risk_level = 'CRITICAL'

        risk_factors = self._get_risk_factors(txn, combined_proba)

        if sender_upi_result and sender_upi_result.risk_level not in ('SAFE', 'LOW'):
            for iss in sender_upi_result.issues:
                risk_factors.append(f"[Sender UPI] {iss}")
            for w in sender_upi_result.warnings:
                risk_factors.append(f"[Sender UPI] {w}")

        if receiver_upi_result and receiver_upi_result.risk_level not in ('SAFE', 'LOW'):
            for iss in receiver_upi_result.issues:
                risk_factors.append(f"[Receiver UPI] {iss}")
            for w in receiver_upi_result.warnings:
                risk_factors.append(f"[Receiver UPI] {w}")

        result = {
            'is_fraud':          bool(pred),
            'fraud_probability': round(combined_proba * 100, 2),
            'ml_score':          round(proba * 100, 2),
            'upi_boost':         round(upi_boost * 100, 2),
            'risk_level':        risk_level,
            'risk_factors':      risk_factors,
            'recommendation':    self._get_recommendation(risk_level),
        }

        if sender_upi_result:
            result['sender_upi_validation'] = {
                'upi_id':          sender_upi,
                'is_valid':        sender_upi_result.is_valid_format,
                'risk_level':      sender_upi_result.risk_level,
                'risk_score':      sender_upi_result.risk_score,
                'verdict':         sender_upi_result.verdict,
                'issues':          sender_upi_result.issues,
                'warnings':        sender_upi_result.warnings,
                'handle':          sender_upi_result.handle,
                'is_known_handle': sender_upi_result.is_known_handle,
                'recommendation':  sender_upi_result.recommendation,
            }

        if receiver_upi_result:
            result['receiver_upi_validation'] = {
                'upi_id':          receiver_upi,
                'is_valid':        receiver_upi_result.is_valid_format,
                'risk_level':      receiver_upi_result.risk_level,
                'risk_score':      receiver_upi_result.risk_score,
                'verdict':         receiver_upi_result.verdict,
                'issues':          receiver_upi_result.issues,
                'warnings':        receiver_upi_result.warnings,
                'handle':          receiver_upi_result.handle,
                'is_known_handle': receiver_upi_result.is_known_handle,
                'recommendation':  receiver_upi_result.recommendation,
            }

        return result

    def check_upi_id(self, upi_id: str) -> dict:
        r = validate_upi_id(upi_id)
        return {
            'upi_id':          upi_id,
            'is_valid':        r.is_valid_format,
            'risk_level':      r.risk_level,
            'risk_score':      r.risk_score,
            'verdict':         r.verdict,
            'issues':          r.issues,
            'warnings':        r.warnings,
            'recommendation':  r.recommendation,
            'handle':          r.handle,
            'username':        r.username,
            'is_known_handle': r.is_known_handle,
        }

    def _get_risk_factors(self, txn: dict, proba: float) -> list:
        factors = []
        if txn.get('amount', 0) > 50000:
            factors.append(f"High transaction amount: \u20b9{txn['amount']:,.0f}")
        if txn.get('device_changed', 0):
            factors.append("Device fingerprint changed recently")
        if txn.get('vpn_detected', 0):
            factors.append("VPN/Proxy usage detected")
        if txn.get('location_mismatch', 0):
            factors.append("Location mismatch detected")
        if txn.get('receiver_account_age_days', 999) < 7:
            factors.append("Receiver account is very new (<7 days)")
        if txn.get('txn_count_last_1hr', 0) > 3:
            factors.append(f"High velocity: {txn['txn_count_last_1hr']} txns in last hour")
        if txn.get('failed_attempts_before', 0) > 1:
            factors.append(f"Multiple failed attempts: {txn['failed_attempts_before']}")
        if txn.get('is_late_night', 0):
            factors.append("Transaction at unusual hours (late night)")
        if txn.get('amount_deviation_ratio', 0) > 5:
            factors.append("Amount significantly deviates from user's average")
        if txn.get('new_receiver', 0):
            factors.append("First-time transaction with this receiver")
        return factors

    def _get_recommendation(self, risk_level: str) -> str:
        return {
            'LOW':      'Transaction appears safe. Proceed normally.',
            'MEDIUM':   'Moderate risk detected. Consider 2FA verification.',
            'HIGH':     'High fraud risk. Recommend OTP re-verification and manual review.',
            'CRITICAL': 'BLOCK TRANSACTION. Extremely high fraud probability. Alert user immediately.'
        }[risk_level]

    def get_model_info(self) -> dict:
        return {
            'best_model':         self.metadata.get('best_model'),
            'trained_at':         self.metadata.get('trained_at'),
            'model_results':      self.metadata.get('model_results', {}),
            'feature_importance': self.metadata.get('feature_importance', {})
        }


if __name__ == '__main__':
    d = FraudDetector()
    print("UPI check:", d.check_upi_id("rahul@okaxis"))
