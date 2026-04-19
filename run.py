#!/usr/bin/env python3
"""
UPI Fraud Detection - Master Setup & Run Script
"""

import os
import sys
import subprocess


def main():
    print("""
    UPI FRAUD DETECTION SYSTEM - SETUP
""")

    if '--skip-install' not in sys.argv:
        print("[0/3] Installing dependencies...")
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt', '-q'])
        print("  Done.")

    # Step 1: Generate dataset
    print("\n[1/3] Generating synthetic UPI transaction dataset...")
    os.makedirs('data', exist_ok=True)
    sys.path.insert(0, os.path.dirname(__file__))
    from src.generate_data import generate_upi_dataset
    if not os.path.exists('data/upi_transactions.csv'):
        df = generate_upi_dataset(50000)
        df.to_csv('data/upi_transactions.csv', index=False)
        print(f"  Dataset saved: data/upi_transactions.csv")
    else:
        print("  Dataset already exists, skipping.")

    # Step 2: Train models
    print("\n[2/3] Training ML models...")
    from src.train_model import main as train_main
    train_main()

    # Step 3: Start Flask app
    print("\n[3/3] Starting web application...")
    print("\n  Open browser at: http://localhost:5000")
    print("  Press Ctrl+C to stop\n")
    os.system(f"{sys.executable} app.py")


if __name__ == '__main__':
    main()
