"""
UPI Fraud Detection - Exploratory Data Analysis
Run this to generate EDA charts and insights saved as PNG files
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import os

sns.set_theme(style='darkgrid')
plt.rcParams['figure.facecolor'] = '#0d1117'
plt.rcParams['axes.facecolor'] = '#161b22'
plt.rcParams['axes.labelcolor'] = '#c9d1d9'
plt.rcParams['xtick.color'] = '#8b949e'
plt.rcParams['ytick.color'] = '#8b949e'
plt.rcParams['text.color'] = '#c9d1d9'
plt.rcParams['grid.color'] = '#21262d'

ACCENT = '#00d4ff'
FRAUD_COLOR = '#ff4b6e'
SAFE_COLOR = '#00ff9d'

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'upi_transactions.csv')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')


def load_data():
    df = pd.read_csv(DATA_PATH)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df


def plot_fraud_distribution(df, ax):
    counts = df['is_fraud'].value_counts()
    colors = [SAFE_COLOR, FRAUD_COLOR]
    bars = ax.bar(['Legitimate', 'Fraudulent'], counts.values, color=colors, width=0.5, edgecolor='none')
    for bar, count in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
                f'{count:,}\n({count/len(df)*100:.1f}%)',
                ha='center', va='bottom', fontsize=10, color='#c9d1d9')
    ax.set_title('Transaction Distribution', color=ACCENT, fontsize=13, fontweight='bold')
    ax.set_ylabel('Count')
    ax.set_ylim(0, counts.max() * 1.15)


def plot_amount_distribution(df, ax):
    legit = df[df['is_fraud'] == 0]['amount'].clip(0, 10000)
    fraud = df[df['is_fraud'] == 1]['amount'].clip(0, 10000)
    ax.hist(legit, bins=50, color=SAFE_COLOR, alpha=0.6, label='Legitimate', density=True)
    ax.hist(fraud, bins=50, color=FRAUD_COLOR, alpha=0.7, label='Fraudulent', density=True)
    ax.set_title('Amount Distribution (clipped at ₹10K)', color=ACCENT, fontsize=13, fontweight='bold')
    ax.set_xlabel('Amount (₹)')
    ax.set_ylabel('Density')
    ax.legend()


def plot_hourly_fraud(df, ax):
    hourly = df.groupby('hour')['is_fraud'].agg(['mean', 'count']).reset_index()
    hourly['fraud_rate'] = hourly['mean'] * 100
    ax.fill_between(hourly['hour'], hourly['fraud_rate'], alpha=0.3, color=FRAUD_COLOR)
    ax.plot(hourly['hour'], hourly['fraud_rate'], color=FRAUD_COLOR, linewidth=2, marker='o', markersize=4)
    ax.set_title('Fraud Rate by Hour of Day', color=ACCENT, fontsize=13, fontweight='bold')
    ax.set_xlabel('Hour')
    ax.set_ylabel('Fraud Rate (%)')
    ax.set_xticks(range(0, 24, 2))


def plot_merchant_fraud(df, ax):
    mc_fraud = df.groupby('merchant_category')['is_fraud'].mean().sort_values(ascending=True) * 100
    colors = [FRAUD_COLOR if v > mc_fraud.median() else SAFE_COLOR for v in mc_fraud.values]
    ax.barh(mc_fraud.index, mc_fraud.values, color=colors, edgecolor='none')
    ax.set_title('Fraud Rate by Merchant Category', color=ACCENT, fontsize=13, fontweight='bold')
    ax.set_xlabel('Fraud Rate (%)')


def plot_app_fraud(df, ax):
    app_stats = df.groupby('app_used').agg(
        fraud_rate=('is_fraud', 'mean'),
        total=('is_fraud', 'count')
    ).reset_index()
    app_stats['fraud_rate'] *= 100
    app_stats = app_stats.sort_values('fraud_rate', ascending=False)
    bars = ax.bar(app_stats['app_used'], app_stats['fraud_rate'],
                  color=ACCENT, alpha=0.8, edgecolor='none')
    ax.set_title('Fraud Rate by UPI App', color=ACCENT, fontsize=13, fontweight='bold')
    ax.set_ylabel('Fraud Rate (%)')
    ax.tick_params(axis='x', rotation=30)


def plot_risk_heatmap(df, ax):
    pivot = df.groupby(['hour', 'day_of_week'])['is_fraud'].mean().unstack(fill_value=0) * 100
    days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    pivot.columns = [days[d] for d in pivot.columns if d < len(days)]
    sns.heatmap(pivot, ax=ax, cmap='RdYlGn_r', linewidths=0.3,
                linecolor='#0d1117', annot=False,
                cbar_kws={'label': 'Fraud Rate (%)'})
    ax.set_title('Fraud Heatmap: Hour vs Day', color=ACCENT, fontsize=13, fontweight='bold')
    ax.set_xlabel('Day of Week')
    ax.set_ylabel('Hour')


def plot_velocity_fraud(df, ax):
    df['vel_bin'] = pd.cut(df['txn_count_last_1hr'], bins=[0,1,2,3,5,100],
                           labels=['0','1','2','3-5','6+'])
    vf = df.groupby('vel_bin', observed=True)['is_fraud'].mean() * 100
    ax.bar(vf.index.astype(str), vf.values, color=FRAUD_COLOR, alpha=0.8, edgecolor='none')
    ax.set_title('Fraud Rate by Transaction Velocity', color=ACCENT, fontsize=13, fontweight='bold')
    ax.set_xlabel('Transactions in Last 1 Hour')
    ax.set_ylabel('Fraud Rate (%)')


def run_eda():
    print("Running EDA...")
    df = load_data()

    print(f"\nDataset: {len(df):,} rows | {df['is_fraud'].mean()*100:.2f}% fraud")
    print(f"Amount: mean=₹{df['amount'].mean():,.0f}, max=₹{df['amount'].max():,.0f}")
    print(f"Columns: {list(df.columns)}")

    fig, axes = plt.subplots(3, 2, figsize=(14, 16))
    fig.suptitle('UPI Fraud Detection — Exploratory Data Analysis',
                 fontsize=16, color=ACCENT, fontweight='bold', y=0.98)
    plt.subplots_adjust(hspace=0.4, wspace=0.35)

    plot_fraud_distribution(df, axes[0, 0])
    plot_amount_distribution(df, axes[0, 1])
    plot_hourly_fraud(df, axes[1, 0])
    plot_merchant_fraud(df, axes[1, 1])
    plot_app_fraud(df, axes[2, 0])
    plot_velocity_fraud(df, axes[2, 1])

    out_path = os.path.join(OUTPUT_DIR, 'eda_report.png')
    plt.savefig(out_path, dpi=120, bbox_inches='tight',
                facecolor='#0d1117', edgecolor='none')
    plt.close()
    print(f"\nEDA chart saved: {out_path}")
    return df


if __name__ == '__main__':
    run_eda()
