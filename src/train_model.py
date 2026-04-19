"""
UPI Fraud Detection - ML Training Pipeline
Uses scikit-learn only (RandomForest, GradientBoosting, ExtraTrees, HistGradientBoosting)
"""

import numpy as np
import pandas as pd
import os
import json
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    ExtraTreesClassifier, HistGradientBoostingClassifier
)
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    average_precision_score, f1_score, roc_curve, precision_recall_curve
)

MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'upi_transactions.csv')


def load_and_preprocess(path=DATA_PATH):
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} transactions | Fraud rate: {df['is_fraud'].mean()*100:.2f}%")

    cat_cols = ['app_used', 'sender_bank', 'receiver_bank', 'merchant_category']
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col + '_enc'] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    feature_cols = [
        'amount', 'hour', 'day_of_week', 'is_weekend', 'is_late_night',
        'app_used_enc', 'sender_bank_enc', 'receiver_bank_enc', 'merchant_category_enc',
        'sender_account_age_days', 'receiver_account_age_days',
        'txn_count_last_1hr', 'txn_count_last_24hr',
        'avg_txn_amount_30d', 'amount_deviation_ratio',
        'device_changed', 'new_receiver', 'location_mismatch',
        'vpn_detected', 'failed_attempts_before',
        'velocity_score', 'cross_bank', 'same_city'
    ]

    X = df[feature_cols].values.astype(np.float64)
    y = df['is_fraud'].values
    return X, y, feature_cols, encoders, df


def evaluate_model(y_true, y_pred, y_proba):
    auc = float(roc_auc_score(y_true, y_proba))
    f1 = float(f1_score(y_true, y_pred))
    ap = float(average_precision_score(y_true, y_proba))
    cm = confusion_matrix(y_true, y_pred).tolist()
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    step = max(1, len(fpr) // 100)
    return {
        'auc': auc, 'f1': f1, 'avg_precision': ap,
        'confusion_matrix': cm,
        'roc': {'fpr': fpr.tolist()[::step], 'tpr': tpr.tolist()[::step]},
        'prc': {'precision': precision.tolist()[::step], 'recall': recall.tolist()[::step]}
    }


def get_feature_importance(model, feature_cols):
    try:
        if hasattr(model, 'feature_importances_'):
            fi = model.feature_importances_
            return dict(sorted(zip(feature_cols, fi.tolist()), key=lambda x: x[1], reverse=True))
    except Exception:
        pass
    return {}


def train_models(X, y, feature_cols):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTrain: {len(X_train)} | Test: {len(X_test)} | Train fraud: {y_train.sum()}")

    results = {}
    trained_models = {}

    print("\n[1/4] Training HistGradientBoostingClassifier...")
    hgb = HistGradientBoostingClassifier(
        max_iter=300, max_depth=6, learning_rate=0.05,
        class_weight='balanced', random_state=42
    )
    hgb.fit(X_train, y_train)
    proba = hgb.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    results['HistGradientBoosting'] = evaluate_model(y_test, pred, proba)
    trained_models['HistGradientBoosting'] = hgb
    print(f"  AUC: {results['HistGradientBoosting']['auc']:.4f} | F1: {results['HistGradientBoosting']['f1']:.4f}")

    print("[2/4] Training RandomForestClassifier...")
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=12, class_weight='balanced',
        random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    proba = rf.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    results['RandomForest'] = evaluate_model(y_test, pred, proba)
    trained_models['RandomForest'] = rf
    print(f"  AUC: {results['RandomForest']['auc']:.4f} | F1: {results['RandomForest']['f1']:.4f}")

    print("[3/4] Training ExtraTreesClassifier...")
    et = ExtraTreesClassifier(
        n_estimators=200, max_depth=12, class_weight='balanced',
        random_state=42, n_jobs=-1
    )
    et.fit(X_train, y_train)
    proba = et.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    results['ExtraTrees'] = evaluate_model(y_test, pred, proba)
    trained_models['ExtraTrees'] = et
    print(f"  AUC: {results['ExtraTrees']['auc']:.4f} | F1: {results['ExtraTrees']['f1']:.4f}")

    print("[4/4] Training GradientBoostingClassifier...")
    gb = GradientBoostingClassifier(
        n_estimators=150, max_depth=5, learning_rate=0.05,
        subsample=0.8, random_state=42
    )
    gb.fit(X_train, y_train)
    proba = gb.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    results['GradientBoosting'] = evaluate_model(y_test, pred, proba)
    trained_models['GradientBoosting'] = gb
    print(f"  AUC: {results['GradientBoosting']['auc']:.4f} | F1: {results['GradientBoosting']['f1']:.4f}")

    best_name = max(results, key=lambda k: results[k]['auc'])
    best_model = trained_models[best_name]
    print(f"\n[BEST] {best_name} (AUC={results[best_name]['auc']:.4f})")

    feat_importance = get_feature_importance(best_model, feature_cols)
    return best_model, best_name, results, feat_importance, X_test, y_test


def save_artifacts(model, encoders, feature_cols, results, feat_importance, best_name):
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model, os.path.join(MODELS_DIR, 'best_model.pkl'))
    joblib.dump(encoders, os.path.join(MODELS_DIR, 'encoders.pkl'))

    metadata = {
        'best_model': best_name,
        'feature_cols': feature_cols,
        'model_results': {
            k: {'auc': v['auc'], 'f1': v['f1'],
                'avg_precision': v['avg_precision'],
                'confusion_matrix': v['confusion_matrix']}
            for k, v in results.items()
        },
        'feature_importance': feat_importance,
        'trained_at': pd.Timestamp.now().isoformat()
    }
    with open(os.path.join(MODELS_DIR, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Artifacts saved to '{MODELS_DIR}/'")


def main():
    print("=" * 60)
    print("  UPI FRAUD DETECTION - ML TRAINING PIPELINE")
    print("=" * 60)

    if not os.path.exists(DATA_PATH):
        print("Generating synthetic dataset...")
        import sys
        sys.path.insert(0, os.path.dirname(__file__))
        from generate_data import generate_upi_dataset
        os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
        df = generate_upi_dataset(50000)
        df.to_csv(DATA_PATH, index=False)

    X, y, feature_cols, encoders, df = load_and_preprocess()
    best_model, best_name, results, feat_importance, X_test, y_test = train_models(X, y, feature_cols)
    save_artifacts(best_model, encoders, feature_cols, results, feat_importance, best_name)

    print("\n" + "=" * 60)
    print("  MODEL PERFORMANCE SUMMARY")
    print("=" * 60)
    for name, metrics in results.items():
        cm = metrics['confusion_matrix']
        print(f"\n{name}:")
        print(f"  ROC-AUC : {metrics['auc']:.4f}")
        print(f"  F1 Score: {metrics['f1']:.4f}")
        print(f"  Avg Prec: {metrics['avg_precision']:.4f}")
        print(f"  CM: TN={cm[0][0]}, FP={cm[0][1]}, FN={cm[1][0]}, TP={cm[1][1]}")

    print(f"\nTraining complete. Best model: {best_name}")
    return best_model, results


if __name__ == '__main__':
    main()
