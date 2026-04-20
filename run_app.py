#!/usr/bin/env python3
from __future__ import annotations

import sys
import os

project_root = os.path.dirname(os.path.abspath(__file__))
anomaly_tool_dir = os.path.join(project_root, "anomaly_tool")

_removed_paths = []
if "" in sys.path:
    sys.path.remove("")
    _removed_paths.append("")
if "." in sys.path:
    sys.path.remove(".")
    _removed_paths.append(".")
if project_root in sys.path:
    sys.path.remove(project_root)
    _removed_paths.append(project_root)

import river
from river import anomaly, compose, preprocessing

for p in reversed(_removed_paths):
    sys.path.insert(0, p)

if anomaly_tool_dir not in sys.path:
    sys.path.insert(0, anomaly_tool_dir)

from flask import Flask, jsonify, render_template, request
import threading
import time
from datetime import datetime
from typing import Optional

from detector import AnomalyDetector
from data_buffer import DataBuffer
from data_generator import DataGenerator, DataStreamConfig

app = Flask(__name__)

detector = AnomalyDetector(
    n_trees=10,
    height=8,
    window_size=250,
    anomaly_threshold=0.5,
    seed=42,
)
buffer = DataBuffer(max_size=100)
generator = DataGenerator(seed=42)

_stream_thread: Optional[threading.Thread] = None
_stream_running = False
_stream_lock = threading.Lock()


def stream_data(interval_ms: int = 1000, config: Optional[DataStreamConfig] = None):
    global _stream_running
    with _stream_lock:
        _stream_running = True

    while True:
        with _stream_lock:
            if not _stream_running:
                break

        data = generator.generate(config)

        result = detector.process(
            cpu_usage=data["cpu_usage"],
            memory_usage=data["memory_usage"],
            request_count=data["request_count"],
            timestamp=data["timestamp"],
        )
        buffer.add(result)

        time.sleep(interval_ms / 1000.0)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/data", methods=["GET"])
def get_data():
    data = buffer.to_dict_list()
    return jsonify(
        {
            "success": True,
            "data": data,
            "total": len(data),
            "threshold": detector.anomaly_threshold,
        }
    )


@app.route("/api/data/<int:result_id>", methods=["GET"])
def get_data_by_id(result_id: int):
    result = buffer.get_by_id(result_id)
    if result is None:
        return jsonify({"success": False, "error": "Data not found"}), 404

    return jsonify(
        {
            "success": True,
            "data": {
                "id": result.id,
                "timestamp": result.timestamp.isoformat(),
                "cpu_usage": result.cpu_usage,
                "memory_usage": result.memory_usage,
                "request_count": result.request_count,
                "anomaly_score": round(result.anomaly_score, 2),
                "is_anomaly": result.is_anomaly,
            },
        }
    )


@app.route("/api/stream/start", methods=["POST"])
def start_stream():
    global _stream_thread, _stream_running

    with _stream_lock:
        if _stream_running:
            return jsonify({"success": True, "message": "Stream already running"})

    data = request.get_json() or {}
    interval_ms = data.get("interval_ms", 500)

    config_dict = data.get("config")
    config = None
    if config_dict:
        config = DataStreamConfig(
            cpu_base=config_dict.get("cpu_base", 30.0),
            cpu_variance=config_dict.get("cpu_variance", 10.0),
            memory_base=config_dict.get("memory_base", 50.0),
            memory_variance=config_dict.get("memory_variance", 5.0),
            request_base=config_dict.get("request_base", 100.0),
            request_variance=config_dict.get("request_variance", 30.0),
            anomaly_probability=config_dict.get("anomaly_probability", 0.05),
            anomaly_cpu_multiplier=config_dict.get("anomaly_cpu_multiplier", 3.0),
            anomaly_memory_multiplier=config_dict.get("anomaly_memory_multiplier", 2.5),
            anomaly_request_multiplier=config_dict.get("anomaly_request_multiplier", 5.0),
        )

    _stream_thread = threading.Thread(
        target=stream_data, args=(interval_ms, config), daemon=True
    )
    _stream_thread.start()

    return jsonify({"success": True, "message": "Stream started", "interval_ms": interval_ms})


@app.route("/api/stream/stop", methods=["POST"])
def stop_stream():
    global _stream_running

    with _stream_lock:
        _stream_running = False

    return jsonify({"success": True, "message": "Stream stopped"})


@app.route("/api/stream/status", methods=["GET"])
def stream_status():
    with _stream_lock:
        running = _stream_running

    return jsonify(
        {
            "success": True,
            "running": running,
            "buffer_size": len(buffer),
            "anomaly_count": len(buffer.get_anomalies()),
            "threshold": detector.anomaly_threshold,
        }
    )


@app.route("/api/threshold", methods=["GET", "PUT"])
def threshold():
    if request.method == "GET":
        return jsonify({"success": True, "threshold": detector.anomaly_threshold})

    data = request.get_json() or {}
    threshold_val = data.get("threshold")

    if threshold_val is None or not (0.0 <= threshold_val <= 1.0):
        return jsonify({"success": False, "error": "Threshold must be between 0.0 and 1.0"}), 400

    detector.set_threshold(threshold_val)
    return jsonify({"success": True, "threshold": detector.anomaly_threshold})


@app.route("/api/clear", methods=["POST"])
def clear_buffer():
    buffer.clear()
    return jsonify({"success": True, "message": "Buffer cleared"})


@app.route("/api/inject", methods=["POST"])
def inject_data():
    data = request.get_json() or {}

    required_fields = ["cpu_usage", "memory_usage", "request_count"]
    missing = [f for f in required_fields if f not in data]
    if missing:
        return (
            jsonify({"success": False, "error": f"Missing required fields: {', '.join(missing)}"}),
            400,
        )

    timestamp = data.get("timestamp")
    if timestamp:
        timestamp = datetime.fromisoformat(timestamp)

    result = detector.process(
        cpu_usage=data["cpu_usage"],
        memory_usage=data["memory_usage"],
        request_count=data["request_count"],
        timestamp=timestamp,
    )
    buffer.add(result)

    return jsonify(
        {
            "success": True,
            "data": {
                "id": result.id,
                "timestamp": result.timestamp.isoformat(),
                "anomaly_score": round(result.anomaly_score, 2),
                "is_anomaly": result.is_anomaly,
            },
        }
    )


@app.route("/api/stats", methods=["GET"])
def get_stats():
    all_data = buffer.get_all()
    if not all_data:
        return jsonify(
            {
                "success": True,
                "stats": {
                    "total_count": 0,
                    "anomaly_count": 0,
                    "anomaly_rate": 0.0,
                    "avg_score": 0.0,
                    "max_score": 0.0,
                },
            }
        )

    scores = [r.anomaly_score for r in all_data]
    anomaly_count = sum(1 for r in all_data if r.is_anomaly)

    return jsonify(
        {
            "success": True,
            "stats": {
                "total_count": len(all_data),
                "anomaly_count": anomaly_count,
                "anomaly_rate": anomaly_count / len(all_data),
                "avg_score": round(sum(scores) / len(scores), 2),
                "max_score": round(max(scores), 2),
            },
        }
    )


if __name__ == "__main__":
    print("=" * 60)
    print("Anomaly Detection Dashboard")
    print("=" * 60)
    print(f"Serving at: http://localhost:5001")
    print("=" * 60)
    
    template_dir = os.path.join(anomaly_tool_dir, "templates")
    app.template_folder = template_dir
    
    app.run(debug=True, host="0.0.0.0", port=5001)
