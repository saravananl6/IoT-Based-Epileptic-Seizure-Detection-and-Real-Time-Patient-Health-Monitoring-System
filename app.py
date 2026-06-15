from flask import Flask, render_template, request, jsonify, session, redirect, url_for, send_file
import numpy as np
import pandas as pd
import json
import os
import time
import uuid
import threading
from datetime import datetime
from functools import wraps
import hashlib

app = Flask(__name__)
app.secret_key = 'epilepsy_iot_secret_key_2024'

# ── In-memory storage (replace with DB in production) ──────────────────────────
users = {}  # {username: {email, password_hash, name}}
reports = {}  # {report_id: {...}}
sessions_data = {}  # live streaming sessions

UPLOAD_FOLDER = 'uploads'
REPORT_FOLDER = 'reports'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

# ── Model loading ───────────────────────────────────────────────────────────────
model = None
scaler = None

def load_model():
    global model, scaler
    try:
        from tensorflow.keras.models import load_model as keras_load
        from sklearn.preprocessing import StandardScaler
        import pickle
        model = keras_load('best_model.h5')
        # Try to load scaler
        if os.path.exists('scaler.pkl'):
            with open('scaler.pkl', 'rb') as f:
                scaler = pickle.load(f)
        else:
            # Create a dummy scaler for demo
            scaler = StandardScaler()
            # Fit with reasonable ranges
            dummy_data = np.array([
                [0, 0, 0, 60, 20, 0.6, 12, 95],
                [100, 1, 10, 180, 100, 1.2, 60, 100],
            ])
            scaler.fit(dummy_data)
        print("Model loaded successfully")
    except Exception as e:
        print(f"Model loading failed: {e}. Using simulation mode.")
        model = None
        scaler = None

CLASSES = {0: "Normal", 1: "Epileptic Seizure", 2: "Cardiac Abnormality", 3: "Respiratory Distress"}
FEATURE_COLS = ["EEG_band_power", "EEG_entropy", "EEG_spike_rate", "heart_rate", "HRV", "RR_interval", "respiration_rate", "SpO2_level"]

def predict_sample(sample_dict):
    """Predict using model or simulate if model not available."""
    global model, scaler
    try:
        if model and scaler:
            input_df = pd.DataFrame([sample_dict])
            input_df = input_df[FEATURE_COLS]
            input_scaled = scaler.transform(input_df)
            input_seq = input_scaled.reshape(1, 8, 1)
            prediction = model.predict(input_seq)[0]
        else:
            # Simulation based on input heuristics
            vals = [sample_dict.get(f, 0) for f in FEATURE_COLS]
            probs = simulate_prediction(vals)
            prediction = np.array(probs)
        predicted_class = int(np.argmax(prediction))
        return {
            'class': predicted_class,
            'label': CLASSES[predicted_class],
            'probabilities': {CLASSES[i]: float(prediction[i]) * 100 for i in range(4)}
        }
    except Exception as e:
        return simulate_fallback(sample_dict)

def simulate_prediction(vals):
    """Rule-based simulation for demo."""
    eeg_band, eeg_entropy, eeg_spike, hr, hrv, rr, rr_rate, spo2 = vals
    probs = [0.25, 0.25, 0.25, 0.25]
    # Epileptic seizure signals
    if eeg_spike > 5 or eeg_entropy > 0.85:
        probs = [0.05, 0.75, 0.10, 0.10]
    # Cardiac signals
    elif hr > 120 or hr < 50 or hrv < 20:
        probs = [0.05, 0.10, 0.75, 0.10]
    # Respiratory distress
    elif spo2 < 90 or rr_rate > 30:
        probs = [0.05, 0.10, 0.10, 0.75]
    # Normal
    elif 60 <= hr <= 100 and spo2 >= 95 and eeg_spike < 2:
        probs = [0.80, 0.05, 0.10, 0.05]
    noise = np.random.dirichlet(np.array(probs) * 10)
    return noise.tolist()

def simulate_fallback(sample_dict):
    vals = [sample_dict.get(f, 0) for f in FEATURE_COLS]
    probs = simulate_prediction(vals)
    predicted_class = int(np.argmax(probs))
    return {
        'class': predicted_class,
        'label': CLASSES[predicted_class],
        'probabilities': {CLASSES[i]: float(probs[i]) * 100 for i in range(4)}
    }

# ── Auth helpers ────────────────────────────────────────────────────────────────
def hash_password(pw):
    return hashlib.sha256(pw.encode()).hexdigest()

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'username' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated

# ── Routes ──────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    if 'username' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        data = request.get_json()
        username = data.get('username', '').strip()
        password = data.get('password', '')
        user = users.get(username)
        if user and user['password'] == hash_password(password):
            session['username'] = username
            session['name'] = user['name']
            session['email'] = user['email']
            return jsonify({'success': True})
        return jsonify({'success': False, 'message': 'Invalid credentials'})
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        data = request.get_json()
        name = data.get('name', '').strip()
        username = data.get('username', '').strip()
        email = data.get('email', '').strip()
        password = data.get('password', '')
        if not all([name, username, email, password]):
            return jsonify({'success': False, 'message': 'All fields required'})
        if username in users:
            return jsonify({'success': False, 'message': 'Username already exists'})
        users[username] = {
            'name': name, 'email': email,
            'password': hash_password(password),
            'joined': datetime.now().strftime('%Y-%m-%d')
        }
        return jsonify({'success': True})
    return render_template('register.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/dashboard')
@login_required
def dashboard():
    user_reports = [r for r in reports.values() if r.get('username') == session['username']]
    total_processed = sum(r.get('rows_processed', 0) for r in user_reports)
    return render_template('dashboard.html',
        username=session['username'],
        name=session['name'],
        email=session['email'],
        total_reports=len(user_reports),
        total_processed=total_processed,
        now=datetime.now()
    )

@app.route('/predict')
@login_required
def predict_page():
    return render_template('predict.html', name=session['name'], now=datetime.now())

@app.route('/api/predict', methods=['POST'])
@login_required
def api_predict():
    data = request.get_json()
    try:
        sample = {f: float(data.get(f, 0)) for f in FEATURE_COLS}
        result = predict_sample(sample)
        return jsonify({'success': True, 'result': result})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/live')
@login_required
def live_page():
    return render_template('live.html', name=session['name'], now=datetime.now())

@app.route('/api/upload_log', methods=['POST'])
@login_required
def upload_log():
    if 'file' not in request.files:
        return jsonify({'success': False, 'message': 'No file uploaded'})
    f = request.files['file']
    if not f.filename.endswith('.csv'):
        return jsonify({'success': False, 'message': 'Only CSV files supported'})
    session_id = str(uuid.uuid4())
    filepath = os.path.join(UPLOAD_FOLDER, f'{session_id}.csv')
    f.save(filepath)
    try:
        df = pd.read_csv(filepath)
        missing = [c for c in FEATURE_COLS if c not in df.columns]
        if missing:
            return jsonify({'success': False, 'message': f'Missing columns: {missing}'})
        sessions_data[session_id] = {
            'filepath': filepath, 'rows': len(df),
            'username': session['username'], 'status': 'ready',
            'predictions': [], 'start_time': None, 'stop': False
        }
        return jsonify({'success': True, 'session_id': session_id, 'rows': len(df), 'columns': list(df.columns)})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/api/stream_predict/<session_id>')
@login_required
def stream_predict(session_id):
    from flask import Response
    sess = sessions_data.get(session_id)
    if not sess:
        return jsonify({'error': 'Session not found'}), 404

    interval = float(request.args.get('interval', 3))
    sess['status'] = 'running'
    sess['stop'] = False
    sess['predictions'] = []
    sess['start_time'] = time.time()

    def generate():
        df = pd.read_csv(sess['filepath'])
        for i, row in df.iterrows():
            if sess.get('stop'):
                yield f"data: {json.dumps({'type': 'stopped', 'row': i})}\n\n"
                break
            sample = {f: float(row.get(f, 0)) for f in FEATURE_COLS}
            result = predict_sample(sample)
            result['row'] = i + 1
            result['total'] = len(df)
            result['timestamp'] = datetime.now().strftime('%H:%M:%S')
            result['input'] = sample
            sess['predictions'].append(result)
            yield f"data: {json.dumps({'type': 'prediction', 'data': result})}\n\n"
            time.sleep(interval)
        else:
            # Completed
            elapsed = time.time() - sess['start_time']
            class_counts = {}
            for p in sess['predictions']:
                lbl = p['label']
                class_counts[lbl] = class_counts.get(lbl, 0) + 1
            report_id = str(uuid.uuid4())[:8]
            report = {
                'id': report_id, 'username': sess['username'],
                'rows_processed': len(sess['predictions']),
                'total_time': round(elapsed, 1),
                'class_counts': class_counts,
                'created_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'predictions': sess['predictions']
            }
            reports[report_id] = report
            sess['status'] = 'done'
            sess['report_id'] = report_id
            yield f"data: {json.dumps({'type': 'complete', 'report_id': report_id, 'report': report})}\n\n"

    return Response(generate(), mimetype='text/event-stream',
                    headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})

@app.route('/api/stop_stream/<session_id>', methods=['POST'])
@login_required
def stop_stream(session_id):
    sess = sessions_data.get(session_id)
    if sess:
        sess['stop'] = True
        elapsed = time.time() - (sess.get('start_time') or time.time())
        class_counts = {}
        for p in sess.get('predictions', []):
            lbl = p['label']
            class_counts[lbl] = class_counts.get(lbl, 0) + 1
        report_id = str(uuid.uuid4())[:8]
        report = {
            'id': report_id, 'username': sess['username'],
            'rows_processed': len(sess.get('predictions', [])),
            'total_time': round(elapsed, 1),
            'class_counts': class_counts,
            'created_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'predictions': sess.get('predictions', []),
            'stopped_early': True
        }
        reports[report_id] = report
        return jsonify({'success': True, 'report_id': report_id})
    return jsonify({'success': False})

@app.route('/reports')
@login_required
def reports_page():
    user_reports = sorted(
        [r for r in reports.values() if r.get('username') == session['username']],
        key=lambda x: x.get('created_at', ''), reverse=True
    )
    return render_template('reports.html', reports=user_reports, name=session['name'], now=datetime.now())

@app.route('/api/report/<report_id>')
@login_required
def get_report(report_id):
    report = reports.get(report_id)
    if not report or report.get('username') != session['username']:
        return jsonify({'error': 'Not found'}), 404
    return jsonify(report)

@app.route('/api/download_report/<report_id>')
@login_required
def download_report(report_id):
    report = reports.get(report_id)
    if not report or report.get('username') != session['username']:
        return "Not found", 404
    lines = [
        f"IoT-EEG/ECG Epilepsy Detection Report",
        f"Report ID: {report_id}",
        f"Generated: {report['created_at']}",
        f"User: {report['username']}",
        f"",
        f"SUMMARY",
        f"-------",
        f"Rows Processed: {report['rows_processed']}",
        f"Total Time: {report['total_time']} seconds",
        f"",
        f"CLASS DISTRIBUTION",
        f"------------------",
    ]
    for cls, cnt in report['class_counts'].items():
        lines.append(f"{cls}: {cnt}")
    lines += ["", "DETAILED PREDICTIONS", "--------------------",
              "Row | Predicted Class | Probabilities"]
    for i, p in enumerate(report.get('predictions', []), 1):
        probs = ', '.join(f"{k}:{v:.1f}%" for k, v in p['probabilities'].items())
        lines.append(f"{i:3d} | {p['label']:25s} | {probs}")
    content = '\n'.join(lines)
    filepath = os.path.join(REPORT_FOLDER, f'report_{report_id}.txt')
    with open(filepath, 'w') as f:
        f.write(content)
    return send_file(filepath, as_attachment=True, download_name=f'report_{report_id}.txt')

if __name__ == '__main__':
    load_model()
    app.run(debug=True, port=5000, threaded=True)
