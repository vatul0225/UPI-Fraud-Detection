"""
UPI Fraud Detection - Flask Web Application (with UPI ID validation)
"""

from flask import Flask, render_template, request, jsonify
import os, sys

# Add both project root and src/ to path so all modules resolve on Windows too
_BASE = os.path.dirname(os.path.abspath(__file__))
_SRC  = os.path.join(_BASE, 'src')
for _p in (_BASE, _SRC):
    if _p not in sys.path:
        sys.path.insert(0, _p)

app = Flask(__name__)
detector = None

def get_detector():
    global detector
    if detector is None:
        try:
            from predict import FraudDetector
            detector = FraudDetector()
        except Exception as e:
            print(f"Error loading model: {e}")
    return detector


@app.route('/')
@app.route('/landing')
def landing():
    return render_template('landing.html')

@app.route('/login')
@app.route('/register')
def auth():
    return render_template('auth.html')

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

@app.route('/app')
def index():
    det = get_detector()
    model_info = det.get_model_info() if det else {}
    return render_template('index.html', model_info=model_info)


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        det = get_detector()
        if not det:
            return jsonify({'error': 'Model not loaded'}), 503
        return jsonify(det.predict(data))
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/check-upi', methods=['POST'])
def check_upi():
    """Standalone UPI ID validation endpoint"""
    try:
        data = request.get_json()
        upi_id = data.get('upi_id', '').strip()
        if not upi_id:
            return jsonify({'error': 'upi_id required'}), 400
        det = get_detector()
        if not det:
            return jsonify({'error': 'Model not loaded'}), 503
        return jsonify(det.check_upi_id(upi_id))
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/model-info')
def model_info():
    try:
        det = get_detector()
        if not det:
            return jsonify({'error': 'Model not loaded'}), 503
        return jsonify(det.get_model_info())
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/batch-predict', methods=['POST'])
def batch_predict():
    try:
        data = request.get_json()
        transactions = data.get('transactions', [])
        if not transactions:
            return jsonify({'error': 'No transactions provided'}), 400
        det = get_detector()
        if not det:
            return jsonify({'error': 'Model not loaded'}), 503
        results = [det.predict(t) for t in transactions[:100]]
        summary = {
            'total':   len(results),
            'flagged': sum(1 for r in results if r['is_fraud']),
            'safe':    sum(1 for r in results if not r['is_fraud']),
            'risk_distribution': {
                lvl: sum(1 for r in results if r['risk_level'] == lvl)
                for lvl in ('LOW','MEDIUM','HIGH','CRITICAL')
            }
        }
        return jsonify({'results': results, 'summary': summary})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/sample-transactions')
def sample_transactions():
    samples = [
        {
            'label': 'Normal Payment (Food Order)',
            'amount': 349.0, 'hour': 13, 'day_of_week': 1,
            'is_weekend': 0, 'is_late_night': 0,
            'app_used': 'PhonePe', 'sender_bank': 'HDFC', 'receiver_bank': 'ICICI',
            'merchant_category': 'Food',
            'sender_account_age_days': 720, 'receiver_account_age_days': 450,
            'txn_count_last_1hr': 1, 'txn_count_last_24hr': 4,
            'avg_txn_amount_30d': 400.0, 'amount_deviation_ratio': 0.13,
            'device_changed': 0, 'new_receiver': 0, 'location_mismatch': 0,
            'vpn_detected': 0, 'failed_attempts_before': 0,
            'velocity_score': 9.0, 'cross_bank': 1, 'same_city': 1,
            'sender_upi_id': 'rahul.sharma@okaxis',
            'receiver_upi_id': 'swiggy.merchant@paytm',
        },
        {
            'label': 'High-Risk Fraud Transfer',
            'amount': 85000.0, 'hour': 3, 'day_of_week': 6,
            'is_weekend': 1, 'is_late_night': 1,
            'app_used': 'BHIM', 'sender_bank': 'SBI', 'receiver_bank': 'Kotak',
            'merchant_category': 'P2P',
            'sender_account_age_days': 3, 'receiver_account_age_days': 1,
            'txn_count_last_1hr': 7, 'txn_count_last_24hr': 22,
            'avg_txn_amount_30d': 600.0, 'amount_deviation_ratio': 140.0,
            'device_changed': 1, 'new_receiver': 1, 'location_mismatch': 1,
            'vpn_detected': 1, 'failed_attempts_before': 4,
            'velocity_score': 92.0, 'cross_bank': 1, 'same_city': 0,
            'sender_upi_id': 'victim123@ybl',
            'receiver_upi_id': 'sbi.helpdesk.refund@okicici',
        },
        {
            'label': 'Medium Risk Recharge',
            'amount': 2499.0, 'hour': 22, 'day_of_week': 4,
            'is_weekend': 0, 'is_late_night': 0,
            'app_used': 'Paytm', 'sender_bank': 'Axis', 'receiver_bank': 'Axis',
            'merchant_category': 'Recharge',
            'sender_account_age_days': 120, 'receiver_account_age_days': 30,
            'txn_count_last_1hr': 2, 'txn_count_last_24hr': 8,
            'avg_txn_amount_30d': 500.0, 'amount_deviation_ratio': 4.0,
            'device_changed': 0, 'new_receiver': 1, 'location_mismatch': 0,
            'vpn_detected': 0, 'failed_attempts_before': 1,
            'velocity_score': 32.0, 'cross_bank': 0, 'same_city': 1,
            'sender_upi_id': 'priya.gupta@axisbank',
            'receiver_upi_id': '99887766@randomhandle',
        }
    ]
    return jsonify(samples)


if __name__ == '__main__':
    print("Starting UPI Fraud Detection Server...")
    print("Visit: http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)
