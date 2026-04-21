from __future__ import annotations

import json
import threading
import time
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
from dataclasses import asdict

from .collector import MetricCollector
from .simulator import DataSimulator
from .anomaly import AnomalyDetector, AnomalyResult


app = Flask(__name__)
CORS(app)

collector = MetricCollector(window_size=100, history_size=1000)
simulator = DataSimulator(seed=42)
detector = AnomalyDetector()

is_running = False
simulator_thread = None
latest_anomalies: dict = {}


def run_simulator():
    global is_running, latest_anomalies
    
    while is_running:
        metrics = simulator.generate_all_metrics()
        timestamp = time.time()
        
        for metric_name, value in metrics.items():
            collector.update(metric_name, value, timestamp)
        
        all_stats = collector.get_all_stats()
        anomalies = detector.detect_all(metrics, all_stats)
        
        latest_anomalies = {}
        for metric_name, result in anomalies.items():
            if result.is_anomaly:
                latest_anomalies[metric_name] = asdict(result)
        
        time.sleep(1)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/stats')
def get_stats():
    stats_data = collector.get_all_stats()
    return jsonify({
        'stats': stats_data,
        'anomalies': latest_anomalies,
        'timestamp': time.time()
    })


@app.route('/api/history')
def get_history():
    limit = request.args.get('limit', 100, type=int)
    history_data = collector.get_all_history(limit)
    return jsonify({
        'history': history_data,
        'timestamp': time.time()
    })


@app.route('/api/start')
def start_simulation():
    global is_running, simulator_thread
    
    if not is_running:
        is_running = True
        simulator_thread = threading.Thread(target=run_simulator, daemon=True)
        simulator_thread.start()
        return jsonify({'status': 'started', 'message': 'Simulation started'})
    
    return jsonify({'status': 'already_running', 'message': 'Simulation is already running'})


@app.route('/api/stop')
def stop_simulation():
    global is_running
    
    if is_running:
        is_running = False
        return jsonify({'status': 'stopped', 'message': 'Simulation stopped'})
    
    return jsonify({'status': 'already_stopped', 'message': 'Simulation is already stopped'})


@app.route('/api/status')
def get_status():
    return jsonify({
        'is_running': is_running,
        'metrics_collected': {name: len(collector.metrics[name].history) for name in collector.metrics}
    })


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
