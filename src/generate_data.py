"""
UPI Fraud Detection - Synthetic Dataset Generator
Generates realistic UPI transaction data with fraud patterns
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import os

np.random.seed(42)
random.seed(42)

def generate_upi_dataset(n_samples=50000):
    """Generate synthetic UPI transaction dataset with fraud labels"""

    # --- Time Features ---
    base_time = datetime(2023, 1, 1)
    timestamps = [base_time + timedelta(minutes=random.randint(0, 525600)) for _ in range(n_samples)]
    hours = [t.hour for t in timestamps]
    days_of_week = [t.weekday() for t in timestamps]

    # --- Transaction Amounts ---
    # Normal: mostly small amounts
    amounts = np.where(
        np.random.rand(n_samples) < 0.85,
        np.random.exponential(scale=500, size=n_samples),
        np.random.uniform(10000, 200000, size=n_samples)
    )
    amounts = np.clip(amounts, 1, 500000).round(2)

    # --- UPI Features ---
    upi_apps = ['PhonePe', 'GPay', 'Paytm', 'BHIM', 'AmazonPay', 'WhatsApp']
    banks = ['SBI', 'HDFC', 'ICICI', 'Axis', 'Kotak', 'PNB', 'BOB', 'Canara']
    merchant_categories = ['P2P', 'Retail', 'Food', 'Travel', 'Bills', 'Recharge', 'eCommerce', 'Investment']

    app_used = np.random.choice(upi_apps, n_samples, p=[0.35, 0.30, 0.15, 0.08, 0.07, 0.05])
    sender_bank = np.random.choice(banks, n_samples)
    receiver_bank = np.random.choice(banks, n_samples)
    merchant_cat = np.random.choice(merchant_categories, n_samples, p=[0.30,0.15,0.12,0.08,0.10,0.08,0.12,0.05])

    # --- Behavioral Features ---
    sender_age_days = np.random.exponential(scale=400, size=n_samples).clip(1, 2000).astype(int)
    receiver_age_days = np.random.exponential(scale=350, size=n_samples).clip(0, 2000).astype(int)

    # Transactions in last hour from sender
    txn_last_1hr = np.random.poisson(lam=1.2, size=n_samples).clip(0, 20)
    txn_last_24hr = np.random.poisson(lam=5, size=n_samples).clip(0, 100)

    # Avg transaction amount for sender
    avg_txn_amount = np.random.exponential(scale=800, size=n_samples).clip(10, 50000)

    # Device fingerprint changed
    device_changed = np.random.choice([0, 1], n_samples, p=[0.95, 0.05])

    # New receiver (first time transacting with this receiver)
    new_receiver = np.random.choice([0, 1], n_samples, p=[0.70, 0.30])

    # Location mismatch (IP location vs registered location)
    location_mismatch = np.random.choice([0, 1], n_samples, p=[0.92, 0.08])

    # VPN/Proxy detected
    vpn_detected = np.random.choice([0, 1], n_samples, p=[0.97, 0.03])

    # Failed attempts before success
    failed_attempts = np.random.poisson(lam=0.3, size=n_samples).clip(0, 5)

    # Transaction velocity score (0-100)
    velocity_score = (txn_last_1hr * 15 + txn_last_24hr * 2 + failed_attempts * 10).clip(0, 100)

    # Amount deviation from average
    amount_deviation = np.abs(amounts - avg_txn_amount) / (avg_txn_amount + 1)

    # Cross-bank indicator
    cross_bank = (sender_bank != receiver_bank).astype(int)

    # Same city indicator
    same_city = np.random.choice([0, 1], n_samples, p=[0.25, 0.75])

    # Weekend indicator
    is_weekend = (np.array(days_of_week) >= 5).astype(int)

    # Late night (11pm - 5am)
    is_late_night = ((np.array(hours) >= 23) | (np.array(hours) <= 5)).astype(int)

    # --- Fraud Label Generation ---
    # Fraud probability based on risk factors
    fraud_score = (
        0.15 * (amounts > 50000).astype(float) +
        0.20 * (amount_deviation > 5).astype(float) +
        0.10 * device_changed +
        0.08 * location_mismatch +
        0.12 * vpn_detected +
        0.08 * (receiver_age_days < 7).astype(float) +
        0.07 * (txn_last_1hr > 3).astype(float) +
        0.06 * (failed_attempts > 1).astype(float) +
        0.05 * is_late_night +
        0.05 * (sender_age_days < 10).astype(float) +
        0.04 * (velocity_score > 50).astype(float)
    )

    fraud_prob = np.clip(fraud_score, 0, 1)
    # Add base fraud rate ~3%
    fraud_label = (np.random.rand(n_samples) < (fraud_prob * 0.4 + 0.008)).astype(int)

    df = pd.DataFrame({
        'transaction_id': [f'TXN{str(i).zfill(8)}' for i in range(n_samples)],
        'timestamp': timestamps,
        'amount': amounts,
        'hour': hours,
        'day_of_week': days_of_week,
        'is_weekend': is_weekend,
        'is_late_night': is_late_night,
        'app_used': app_used,
        'sender_bank': sender_bank,
        'receiver_bank': receiver_bank,
        'merchant_category': merchant_cat,
        'sender_account_age_days': sender_age_days,
        'receiver_account_age_days': receiver_age_days,
        'txn_count_last_1hr': txn_last_1hr,
        'txn_count_last_24hr': txn_last_24hr,
        'avg_txn_amount_30d': avg_txn_amount,
        'amount_deviation_ratio': amount_deviation.round(4),
        'device_changed': device_changed,
        'new_receiver': new_receiver,
        'location_mismatch': location_mismatch,
        'vpn_detected': vpn_detected,
        'failed_attempts_before': failed_attempts,
        'velocity_score': velocity_score.round(2),
        'cross_bank': cross_bank,
        'same_city': same_city,
        'is_fraud': fraud_label
    })

    print(f"Dataset generated: {n_samples} transactions")
    print(f"Fraud rate: {fraud_label.mean()*100:.2f}%")
    print(f"Fraud transactions: {fraud_label.sum()}")
    return df


if __name__ == '__main__':
    os.makedirs('data', exist_ok=True)
    df = generate_upi_dataset(50000)
    df.to_csv('data/upi_transactions.csv', index=False)
    print("Saved to data/upi_transactions.csv")
    print(df.head())
    print(df.describe())
