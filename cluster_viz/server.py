from __future__ import annotations

import json
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

from river import cluster


@dataclass
class ClusterState:
    centers: dict[int, dict[int, float]] = field(default_factory=dict)
    center_trajectories: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    samples: list[dict[str, Any]] = field(default_factory=list)
    current_step: int = 0
    is_playing: bool = False
    speed: float = 1.0
    n_clusters: int = 5
    total_samples: int = 0


class OnlineClusteringEngine:
    def __init__(self, n_clusters: int = 5, halflife: float = 0.1):
        self.n_clusters = n_clusters
        self.kmeans = cluster.KMeans(n_clusters=n_clusters, halflife=halflife, sigma=2, seed=42)
        self.state = ClusterState(n_clusters=n_clusters)
        self._init_trajectories()
        self._data_generator = self._create_data_generator()
        
    def _init_trajectories(self):
        for i in range(self.n_clusters):
            center = dict(self.kmeans.centers[i])
            self.state.center_trajectories[i] = [{
                'x': center.get(0, 0),
                'y': center.get(1, 0),
                'z': center.get(2, 0),
                'step': 0
            }]
        self.state.centers = {i: dict(self.kmeans.centers[i]) for i in range(self.n_clusters)}
    
    def _create_data_generator(self):
        n_centers = 5
        true_centers = [
            np.array([-6, -6, -6]),
            np.array([6, -6, 2]),
            np.array([-6, 6, 2]),
            np.array([6, 6, -4]),
            np.array([0, 0, 6])
        ]
        
        while True:
            center_idx = random.randint(0, n_centers - 1)
            center = true_centers[center_idx]
            noise = np.random.randn(3) * 0.8
            point = center + noise
            yield {0: float(point[0]), 1: float(point[1]), 2: float(point[2])}
    
    def process_next_sample(self) -> dict[str, Any]:
        x = next(self._data_generator)
        
        cluster_id = self.kmeans.predict_one(x)
        
        sample_data = {
            'x': x[0],
            'y': x[1],
            'z': x[2],
            'cluster': cluster_id,
            'step': self.state.current_step
        }
        self.state.samples.append(sample_data)
        
        self.kmeans.learn_one(x)
        
        self.state.current_step += 1
        self.state.total_samples = self.state.current_step
        
        self.state.centers = {i: dict(self.kmeans.centers[i]) for i in range(self.n_clusters)}
        for i in range(self.n_clusters):
            center = self.state.centers[i]
            self.state.center_trajectories[i].append({
                'x': center.get(0, 0),
                'y': center.get(1, 0),
                'z': center.get(2, 0),
                'step': self.state.current_step
            })
        
        return sample_data
    
    def get_state(self) -> dict[str, Any]:
        return {
            'centers': {
                str(k): {
                    'x': v.get(0, 0),
                    'y': v.get(1, 0),
                    'z': v.get(2, 0)
                } for k, v in self.state.centers.items()
            },
            'center_trajectories': {
                str(k): v for k, v in self.state.center_trajectories.items()
            },
            'samples': self.state.samples,
            'current_step': self.state.current_step,
            'is_playing': self.state.is_playing,
            'speed': self.state.speed,
            'n_clusters': self.state.n_clusters,
            'total_samples': self.state.total_samples
        }
    
    def reset(self):
        self.kmeans = cluster.KMeans(
            n_clusters=self.n_clusters, 
            halflife=0.1, 
            sigma=2, 
            seed=42
        )
        self.state = ClusterState(n_clusters=self.n_clusters)
        self._data_generator = self._create_data_generator()
        self._init_trajectories()


app = Flask(__name__)
CORS(app)

engine = OnlineClusteringEngine(n_clusters=5)
play_thread = None
play_lock = threading.Lock()


def play_loop():
    global engine
    while True:
        with play_lock:
            if not engine.state.is_playing:
                break
            engine.process_next_sample()
        
        time.sleep(0.1 / engine.state.speed)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/state')
def get_state():
    return jsonify(engine.get_state())


@app.route('/api/step', methods=['POST'])
def step():
    sample = engine.process_next_sample()
    return jsonify({
        'sample': sample,
        'state': engine.get_state()
    })


@app.route('/api/play', methods=['POST'])
def play():
    global play_thread
    with play_lock:
        engine.state.is_playing = True
    
    if play_thread is None or not play_thread.is_alive():
        play_thread = threading.Thread(target=play_loop, daemon=True)
        play_thread.start()
    
    return jsonify({'status': 'playing', 'state': engine.get_state()})


@app.route('/api/pause', methods=['POST'])
def pause():
    with play_lock:
        engine.state.is_playing = False
    return jsonify({'status': 'paused', 'state': engine.get_state()})


@app.route('/api/speed', methods=['POST'])
def set_speed():
    data = request.get_json()
    speed = data.get('speed', 1.0)
    engine.state.speed = max(0.1, min(10.0, speed))
    return jsonify({'speed': engine.state.speed, 'state': engine.get_state()})


@app.route('/api/reset', methods=['POST'])
def reset():
    global play_thread
    with play_lock:
        engine.state.is_playing = False
    
    engine.reset()
    return jsonify({'status': 'reset', 'state': engine.get_state()})


@app.route('/api/batch', methods=['POST'])
def process_batch():
    data = request.get_json()
    n = data.get('n', 10)
    samples = []
    for _ in range(n):
        samples.append(engine.process_next_sample())
    return jsonify({
        'samples': samples,
        'state': engine.get_state()
    })


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)
