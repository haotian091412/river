from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from flask import Flask, render_template, jsonify, request
from flask_cors import CORS
from flask_socketio import SocketIO, emit

from river import datasets, linear_model, optim, preprocessing, metrics

app = Flask(__name__)
app.config['SECRET_KEY'] = 'loss-landscape-viz'
CORS(app, resources={r"/*": {"origins": "*"}})
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading', logger=True, engineio_logger=True)


@dataclass
class TrainingState:
    is_running: bool = False
    current_step: int = 0
    model_name: str = "default"
    history: list[dict[str, Any]] = field(default_factory=list)
    model: Any = None
    scaler: Any = None
    metric: Any = None
    dataset: Any = None
    dataset_iter: Any = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    optimizer_type: str = "sgd"
    lr: float = 0.01


training_states: dict[str, TrainingState] = {}
active_model_name: str = None


def create_model(optimizer_type: str = "sgd", lr: float = 0.01):
    print(f"[DEBUG] Creating model with optimizer={optimizer_type}, lr={lr}")
    
    if optimizer_type == "sgd":
        optimizer = optim.SGD(lr)
    elif optimizer_type == "adam":
        optimizer = optim.Adam(lr)
    elif optimizer_type == "rmsprop":
        optimizer = optim.RMSProp(lr)
    else:
        optimizer = optim.SGD(lr)
    
    scaler = preprocessing.StandardScaler()
    model = linear_model.LogisticRegression(optimizer=optimizer)
    metric = metrics.Accuracy()
    dataset = datasets.Phishing()
    
    print(f"[DEBUG] Model created: LogisticRegression with {optimizer_type}")
    return scaler, model, metric, dataset


def get_model_weights(model):
    weights = dict(model.weights)
    weights['_intercept'] = model.intercept
    return weights


def compute_loss_around_point(model, scaler, x, y_true, center_weights, grid_size=15, range_factor=2.0):
    print(f"[DEBUG] Computing loss surface with grid_size={grid_size}")
    
    weights = center_weights
    weight_keys = [k for k in weights.keys() if k != '_intercept']
    
    if len(weight_keys) < 2:
        weight_keys = list(weights.keys())[:2] if len(weights) >= 2 else list(weights.keys())
    
    if len(weight_keys) < 2:
        print("[DEBUG] Not enough weights, returning None")
        return None, None, None
    
    w1_key, w2_key = weight_keys[0], weight_keys[1]
    w1_center = weights[w1_key]
    w2_center = weights[w2_key]
    
    print(f"[DEBUG] Using weights: {w1_key}={w1_center:.4f}, {w2_key}={w2_center:.4f}")
    
    range_val = max(abs(w1_center), abs(w2_center), 0.1) * range_factor
    
    w1_grid = np.linspace(w1_center - range_val, w1_center + range_val, grid_size)
    w2_grid = np.linspace(w2_center - range_val, w2_center + range_val, grid_size)
    
    W1, W2 = np.meshgrid(w1_grid, w2_grid)
    loss_surface = np.zeros_like(W1)
    
    x_scaled = scaler.transform_one(x)
    
    intercept = weights.get('_intercept', 0.0)
    
    for i in range(grid_size):
        for j in range(grid_size):
            raw_pred = intercept
            
            for key, val in weights.items():
                if key == '_intercept':
                    continue
                if key == w1_key:
                    weight_val = W1[i, j]
                elif key == w2_key:
                    weight_val = W2[i, j]
                else:
                    weight_val = val
                
                if key in x_scaled:
                    raw_pred += weight_val * x_scaled[key]
            
            loss = model.loss(y_true, raw_pred)
            loss_surface[i, j] = loss
    
    print(f"[DEBUG] Loss surface computed, min={loss_surface.min():.4f}, max={loss_surface.max():.4f}")
    return W1.tolist(), W2.tolist(), loss_surface.tolist()


def compute_curvature(loss_surface):
    surface = np.array(loss_surface)
    grad_y, grad_x = np.gradient(surface)
    grad2_y, grad2_x = np.gradient(grad_y), np.gradient(grad_x)
    curvature = np.abs(grad2_x) + np.abs(grad2_y)
    return curvature.tolist()


def training_loop(model_name: str):
    global training_states
    
    print(f"[DEBUG] Starting training loop for model: {model_name}")
    
    state = training_states.get(model_name)
    if not state:
        print(f"[ERROR] Model {model_name} not found!")
        return
    
    while state.is_running:
        with state.lock:
            try:
                x, y_true = next(state.dataset_iter)
            except StopIteration:
                print(f"[DEBUG] Dataset exhausted for model: {model_name}")
                state.is_running = False
                socketio.emit('training_complete', {'model_name': model_name})
                break
            
            try:
                state.scaler.learn_one(x)
                x_scaled = state.scaler.transform_one(x)
                
                y_pred_label = state.model.predict_one(x_scaled)
                state.metric.update(y_true, y_pred_label)
                
                current_weights = get_model_weights(state.model)
                raw_pred = state.model._raw_dot_one(x_scaled)
                current_loss = state.model.loss(y_true, raw_pred)
                
                state.model.learn_one(x_scaled, y_true)
                
                step_data = {
                    'step': state.current_step,
                    'model_name': model_name,
                    'loss': float(current_loss),
                    'accuracy': float(state.metric.get()),
                    'weights': {k: float(v) for k, v in current_weights.items()},
                    'timestamp': time.time()
                }
                
                state.history.append(step_data)
                state.current_step += 1
                
                W1, W2, loss_surface = None, None, None
                curvature = None
                
                if state.current_step % 5 == 0 or len(state.history) == 1:
                    try:
                        W1, W2, loss_surface = compute_loss_around_point(
                            state.model, state.scaler, x, y_true, current_weights
                        )
                        if loss_surface:
                            curvature = compute_curvature(loss_surface)
                    except Exception as e:
                        print(f"[ERROR] Failed to compute surface: {e}")
                        import traceback
                        traceback.print_exc()
                
                emit_data = {
                    **step_data,
                    'surface': {
                        'W1': W1,
                        'W2': W2,
                        'loss': loss_surface,
                        'curvature': curvature
                    } if W1 else None
                }
                
                socketio.emit('training_update', emit_data)
                
                if state.current_step % 10 == 0:
                    print(f"[DEBUG] Step {state.current_step}: loss={current_loss:.4f}, accuracy={state.metric.get():.4f}")
                    
            except Exception as e:
                print(f"[ERROR] Training error at step {state.current_step}: {e}")
                import traceback
                traceback.print_exc()
        
        socketio.sleep(0.05)
    
    print(f"[DEBUG] Training loop ended for model: {model_name}")


@app.route('/')
def index():
    print("[DEBUG] Serving index page")
    return render_template('index.html')


@app.route('/api/health')
def health_check():
    return jsonify({
        'status': 'ok',
        'models': list(training_states.keys()),
        'active_model': active_model_name
    })


@app.route('/api/models')
def list_models():
    return jsonify({
        'models': list(training_states.keys()),
        'active': active_model_name
    })


@app.route('/api/history/<model_name>')
def get_history(model_name):
    state = training_states.get(model_name)
    if not state:
        return jsonify({'error': 'Model not found'}), 404
    return jsonify({
        'model_name': model_name,
        'history': state.history,
        'current_step': state.current_step,
        'is_running': state.is_running
    })


@app.route('/api/test_create', methods=['POST'])
def test_create():
    global training_states, active_model_name
    
    data = request.json or {}
    model_name = data.get('name', 'test_model')
    optimizer_type = data.get('optimizer', 'sgd')
    lr = data.get('lr', 0.01)
    
    print(f"[API TEST] Creating model: {model_name}")
    
    if model_name in training_states:
        return jsonify({'error': f'Model {model_name} already exists'}), 400
    
    scaler, model, metric, dataset = create_model(optimizer_type, lr)
    
    state = TrainingState(
        model_name=model_name,
        model=model,
        scaler=scaler,
        metric=metric,
        dataset=dataset,
        dataset_iter=iter(dataset),
        optimizer_type=optimizer_type,
        lr=lr
    )
    
    training_states[model_name] = state
    active_model_name = model_name
    
    return jsonify({
        'success': True,
        'name': model_name,
        'optimizer': optimizer_type,
        'lr': lr,
        'total_models': len(training_states)
    })


@app.route('/api/test_start/<model_name>', methods=['POST'])
def test_start(model_name):
    global training_states
    
    print(f"[API TEST] Starting training for: {model_name}")
    
    state = training_states.get(model_name)
    if not state:
        return jsonify({'error': f'Model {model_name} not found'}), 404
    
    if state.is_running:
        return jsonify({'error': f'Model {model_name} is already running'}), 400
    
    state.is_running = True
    socketio.start_background_task(training_loop, model_name)
    
    return jsonify({
        'success': True,
        'model_name': model_name,
        'is_running': True
    })


@socketio.on('connect')
def handle_connect():
    print(f'[SOCKET] Client connected: {request.sid}')
    emit('connected', {
        'status': 'connected',
        'models': list(training_states.keys()),
        'active_model': active_model_name
    })


@socketio.on('disconnect')
def handle_disconnect():
    print(f'[SOCKET] Client disconnected: {request.sid}')


@socketio.on('create_model')
def handle_create_model(data):
    global training_states, active_model_name
    
    print(f'[SOCKET] create_model received: {data}')
    
    model_name = data.get('name', 'default')
    optimizer_type = data.get('optimizer', 'sgd')
    lr = data.get('lr', 0.01)
    
    if model_name in training_states:
        print(f'[SOCKET] Model {model_name} already exists')
        emit('error', {'message': f'Model {model_name} already exists'})
        return
    
    try:
        scaler, model, metric, dataset = create_model(optimizer_type, lr)
        
        state = TrainingState(
            model_name=model_name,
            model=model,
            scaler=scaler,
            metric=metric,
            dataset=dataset,
            dataset_iter=iter(dataset),
            optimizer_type=optimizer_type,
            lr=lr
        )
        
        training_states[model_name] = state
        active_model_name = model_name
        
        print(f'[SOCKET] Model {model_name} created successfully')
        
        emit('model_created', {
            'name': model_name,
            'optimizer': optimizer_type,
            'lr': lr,
            'success': True
        })
        
    except Exception as e:
        print(f'[SOCKET ERROR] Failed to create model: {e}')
        import traceback
        traceback.print_exc()
        emit('error', {'message': f'Failed to create model: {str(e)}'})


@socketio.on('start_training')
def handle_start_training(data):
    global training_states
    
    print(f'[SOCKET] start_training received: {data}')
    
    model_name = data.get('model_name', active_model_name)
    state = training_states.get(model_name)
    
    if not state:
        print(f'[SOCKET ERROR] Model {model_name} not found')
        emit('error', {'message': f'Model {model_name} not found'})
        return
    
    if state.is_running:
        print(f'[SOCKET] Model {model_name} is already running')
        emit('error', {'message': f'Model {model_name} is already running'})
        return
    
    try:
        state.is_running = True
        socketio.start_background_task(training_loop, model_name)
        
        print(f'[SOCKET] Training started for {model_name}')
        emit('training_started', {
            'model_name': model_name,
            'success': True
        })
        
    except Exception as e:
        print(f'[SOCKET ERROR] Failed to start training: {e}')
        import traceback
        traceback.print_exc()
        emit('error', {'message': f'Failed to start training: {str(e)}'})


@socketio.on('pause_training')
def handle_pause_training(data):
    global training_states
    
    print(f'[SOCKET] pause_training received: {data}')
    
    model_name = data.get('model_name', active_model_name)
    state = training_states.get(model_name)
    
    if not state:
        emit('error', {'message': f'Model {model_name} not found'})
        return
    
    state.is_running = False
    print(f'[SOCKET] Training paused for {model_name}')
    emit('training_paused', {'model_name': model_name})


@socketio.on('switch_model')
def handle_switch_model(data):
    global active_model_name
    
    print(f'[SOCKET] switch_model received: {data}')
    
    model_name = data.get('model_name')
    if model_name not in training_states:
        emit('error', {'message': f'Model {model_name} not found'})
        return
    
    active_model_name = model_name
    state = training_states[model_name]
    
    print(f'[SOCKET] Switched to model: {model_name}')
    
    emit('model_switched', {
        'model_name': model_name,
        'history': state.history,
        'current_step': state.current_step,
        'is_running': state.is_running
    })


@socketio.on('get_step_details')
def handle_get_step_details(data):
    global training_states
    
    model_name = data.get('model_name', active_model_name)
    step_idx = data.get('step_index', -1)
    
    state = training_states.get(model_name)
    if not state:
        emit('error', {'message': f'Model {model_name} not found'})
        return
    
    if step_idx < 0 or step_idx >= len(state.history):
        step_idx = len(state.history) - 1
    
    if step_idx < 0:
        emit('error', {'message': 'No history available'})
        return
    
    step_data = state.history[step_idx]
    emit('step_details', {
        'model_name': model_name,
        'step': step_data,
        'step_index': step_idx
    })


if __name__ == '__main__':
    print("=" * 50)
    print("Loss Landscape 3D Visualization Server")
    print("=" * 50)
    print(f"Starting server on http://localhost:5003")
    print(f"API Test endpoints:")
    print(f"  GET  /api/health          - Health check")
    print(f"  POST /api/test_create     - Test creating a model")
    print(f"  POST /api/test_start/<name> - Test starting training")
    print("=" * 50)
    
    socketio.run(app, debug=False, host='0.0.0.0', port=5003, allow_unsafe_werkzeug=True)
