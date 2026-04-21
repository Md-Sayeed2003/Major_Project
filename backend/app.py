
import os
import json
import random
import datetime

from flask import Flask, request, jsonify

# ── CORS headers (no flask-cors needed) ──────────────────────────────────────
from functools import wraps

def add_cors(f):
    @wraps(f)
    def wrapped(*args, **kwargs):
        response = f(*args, **kwargs)
        if not isinstance(response, tuple):
            response = (response,)
        resp_obj = response[0]
        resp_obj.headers['Access-Control-Allow-Origin']  = '*'
        resp_obj.headers['Access-Control-Allow-Headers'] = 'Content-Type'
        resp_obj.headers['Access-Control-Allow-Methods'] = 'GET,POST,OPTIONS'
        return resp_obj
    return wrapped

app = Flask(__name__)

# ── load model ────────────────────────────────────────────────────────────────
from ml_model import CICDPredictor

predictor = CICDPredictor()
predictor._load()   # loads from disk (trains if not present)

# in-memory feedback store
feedback_store = []

# ── helpers ───────────────────────────────────────────────────────────────────
STAGES   = ['build', 'test', 'deploy']
BRANCHES = ['main', 'develop', 'feature', 'hotfix', 'release']

def _random_log():
    stage  = random.choice(STAGES)
    branch = random.choice(BRANCHES)
    cpu    = round(random.uniform(15, 98), 2)
    mem    = round(random.uniform(15, 96), 2)
    tpr    = round(random.uniform(40, 100), 2)
    bt     = round(random.uniform(30, 500), 2)
    et     = round(random.uniform(10, 400), 2)
    pfc    = random.randint(0, 8)
    ua     = random.randint(1, 20)
    hour   = random.randint(0, 23)
    dow    = random.randint(0, 6)
    ts     = (datetime.datetime.now() -
              datetime.timedelta(minutes=random.randint(1, 1440))
              ).strftime('%Y-%m-%d %H:%M:%S')
    # quick risk score for label
    score  = (cpu/100)*0.25 + (mem/100)*0.20 + ((100-tpr)/100)*0.30 + min(pfc/10,1)*0.15
    result = 'FAILURE' if score > 0.45 else 'SUCCESS'
    return {
        'timestamp': ts, 'stage': stage, 'branch': branch,
        'build_time': bt, 'execution_time': et,
        'cpu_usage': cpu, 'memory_usage': mem,
        'test_pass_rate': tpr, 'previous_failure_count': pfc,
        'user_activity': ua, 'hour': hour, 'day_of_week': dow,
        'result': result,
    }


# ── routes ────────────────────────────────────────────────────────────────────

@app.before_request
def handle_options():
    if request.method == 'OPTIONS':
        from flask import Response
        r = Response()
        r.headers['Access-Control-Allow-Origin']  = '*'
        r.headers['Access-Control-Allow-Headers'] = 'Content-Type'
        r.headers['Access-Control-Allow-Methods'] = 'GET,POST,OPTIONS'
        return r, 200


@app.route('/', methods=['GET'])
def index():
    return jsonify({
        'service': 'AIOps CI/CD Pipeline Optimizer',
        'version': '1.0.0',
        'endpoints': ['/predict', '/metrics', '/logs', '/retrain'],
        'models': ['logistic_regression', 'random_forest',
                   'gradient_boosting', 'ensemble'],
    })


@app.route('/predict', methods=['POST', 'OPTIONS'])
def predict():
    """
    Body (JSON):
      build_time, test_pass_rate, cpu_usage, memory_usage,
      branch, stage, execution_time, previous_failure_count,
      user_activity, hour, day_of_week
    """
    data = request.get_json(force=True, silent=True) or {}

    # defaults so every field is present
    defaults = {
        'build_time': 200, 'test_pass_rate': 80, 'cpu_usage': 50,
        'memory_usage': 50, 'branch': 'main', 'stage': 'build',
        'execution_time': 120, 'previous_failure_count': 0,
        'user_activity': 5, 'hour': 12, 'day_of_week': 1,
    }
    defaults.update(data)

    try:
        result = predictor.predict(defaults)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

    risk = ('HIGH'     if result['final_probability'] > 70 else
            'MODERATE' if result['final_probability'] > 40 else 'LOW')

    return jsonify({
        'input':               defaults,
        'predictions':         result['models'],
        'ensemble': {
            'probability':  result['final_probability'],
            'prediction':   result['final_prediction'],
            'label':        'FAILURE' if result['final_prediction'] else 'SUCCESS',
            'risk_level':   risk,
        },
        'feature_importance':  result['feature_importance'],
        'timestamp':           datetime.datetime.now().isoformat(),
    })


@app.route('/metrics', methods=['GET'])
def metrics():
    """Returns accuracy, precision, recall, F1, ROC-AUC for all models."""
    m = predictor.get_metrics()
    # rename keys for frontend clarity
    mapping = {'lr': 'logistic_regression', 'rf': 'random_forest',
               'gb': 'gradient_boosting',   'ensemble': 'ensemble'}
    out = {mapping.get(k, k): v for k, v in m.items()}
    return jsonify({'metrics': out, 'dataset_size': 2000, 'test_split': 0.25})


@app.route('/logs', methods=['GET'])
def logs():
    """Returns n random pipeline log samples (default 20)."""
    n    = min(int(request.args.get('n', 20)), 100)
    data = [_random_log() for _ in range(n)]
    return jsonify({'logs': data, 'count': n})


@app.route('/retrain', methods=['POST', 'OPTIONS'])
def retrain():
    """
    Mock feedback-loop endpoint.
    Accepts { input, actual_label } and simulates retraining.
    """
    data = request.get_json(force=True, silent=True) or {}
    feedback_store.append({
        'input':        data.get('input', {}),
        'actual_label': data.get('actual_label', -1),
        'received_at':  datetime.datetime.now().isoformat(),
    })
    # simulate drift metric
    acc_delta = round(random.uniform(0.1, 0.8), 2)
    return jsonify({
        'status':           'Feedback received',
        'total_feedback':   len(feedback_store),
        'retrain_triggered': len(feedback_store) % 10 == 0,
        'accuracy_delta':   f'+{acc_delta}%' if len(feedback_store) % 10 == 0 else 'pending',
        'message': ('Model retrained with new feedback batch!'
                    if len(feedback_store) % 10 == 0 else
                    f'Feedback stored. Retraining at {10 - len(feedback_store)%10} more samples.'),
    })


# ── entry point ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("Starting AIOps CI/CD API on http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)
