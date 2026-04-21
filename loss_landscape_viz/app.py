from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from flask import Flask, render_template, jsonify
from flask_socketio import SocketIO, emit

from river import datasets, linear_model, optim, preprocessing, metrics

app = Flask(__name__)
app.config['SECRET_KEY'] = 'loss-landscape-viz'
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')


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


training_states: dict[str, TrainingState] = {}
active_model_name: str = "default"


def create_model(optimizer_type: str = "sgd", lr: float = 0.01):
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
    
    return scaler, model, metric, dataset


def get_model_weights(model):
    weights = dict(model.weights)
    weights['_intercept'] = model.intercept
    return weights


def compute_loss_around_point(model, scaler, x, y_true, center_weights, grid_size=20, range_factor=2.0):
    weights = center_weights
    weight_keys = [k for k in weights.keys() if k != '_intercept']
    
    if len(weight_keys) < 2:
        weight_keys = list(weights.keys())[:2] if len(weights) >= 2 else list(weights.keys())
    
    if len(weight_keys) < 2:
        return None, None, None
    
    w1_key, w2_key = weight_keys[0], weight_keys[1]
    w1_center = weights[w1_key]
    w2_center = weights[w2_key]
    
    range_val = max(abs(w1_center), abs(w2_center), 0.1) * range_factor
    
    w1_grid = np.linspace(w1_center - range_val, w1_center + range_val, grid_size)
    w2_grid = np.linspace(w2_center - range_val, w2_center + range_val, grid_size)
    
    W1, W2 = np.meshgrid(w1_grid, w2_grid)
    loss_surface = np.zeros_like(W1)
    
    original_w1 = model.weights.get(w1_key, 0)
    original_w2 = model.weights.get(w2_key, 0)
    original_intercept = model.intercept
    
    x_scaled = scaler.transform_one(x)
    
    for i in range(grid_size):
        for j in range(grid_size):
            model.weights[w1_key] = W1[i, j]
            model.weights[w2_key] = W2[i, j]
            
            y_pred = model._raw_dot_one(x_scaled)
            loss = model.loss(y_true, y_pred)
            loss_surface[i, j] = loss
    
    model.weights[w1_key] = original_w1
    model.weights[w2_key] = original_w2
    model.intercept = original_intercept
    
    return W1.tolist(), W2.tolist(), loss_surface.tolist()


def compute_curvature(loss_surface):
    surface = np.array(loss_surface)
    grad_y, grad_x = np.gradient(surface)
    grad2_y, grad2_x = np.gradient(grad_y), np.gradient(grad_x)
    curvature = np.abs(grad2_x) + np.abs(grad2_y)
    return curvature.tolist()


def training_loop(model_name: str):
    global training_states
    
    state = training_states.get(model_name)
    if not state:
        return
    
    while state.is_running:
        with state.lock:
            try:
                x, y_true = next(state.dataset_iter)
            except StopIteration:
                state.is_running = False
                socketio.emit('training_complete', {'model_name': model_name})
                break
            
            state.scaler.learn_one(x)
            x_scaled = state.scaler.transform_one(x)
            
            y_pred = state.model.predict_one(x_scaled)
            state.metric.update(y_true, y_pred)
            
            current_weights = get_model_weights(state.model)
            raw_pred = state.model._raw_dot_one(x_scaled)
            current_loss = state.model.loss(y_true, raw_pred)
            
            state.model.learn_one(x_scaled, y_true)
            
            if state.current_step % 100 == 0:
                print(f'Step {state.current_step}: weights = {list(current_weights.keys())}, loss = {current_loss:.6f}')
            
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
            
            weight_keys = [k for k in current_weights.keys() if k != '_intercept']
            
            if state.current_step % 5 == 0 and len(weight_keys) >= 2:
                W1, W2, loss_surface = compute_loss_around_point(
                    state.model, state.scaler, x, y_true, current_weights
                )
                if loss_surface:
                    curvature = compute_curvature(loss_surface)
            
            socketio.emit('training_update', {
                **step_data,
                'surface': {
                    'W1': W1,
                    'W2': W2,
                    'loss': loss_surface,
                    'curvature': curvature
                } if W1 else None
            })
        
        socketio.sleep(0.05)


@app.route('/')
def index():
    return render_template('index.html')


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


@socketio.on('connect')
def handle_connect():
    print('Client connected')
    emit('connected', {'status': 'connected'})


@socketio.on('disconnect')
def handle_disconnect():
    print('Client disconnected')


@socketio.on('create_model')
def handle_create_model(data):
    global training_states, active_model_name
    
    print(f'收到 create_model 事件: {data}')
    print(f'当前 training_states: {list(training_states.keys())}')
    
    model_name = data.get('name', 'default')
    optimizer_type = data.get('optimizer', 'sgd')
    lr = data.get('lr', 0.01)
    
    if model_name in training_states:
        print(f'模型 {model_name} 已存在')
        emit('error', {'message': f'Model {model_name} already exists'})
        return
    
    print(f'创建新模型: {model_name}')
    
    scaler, model, metric, dataset = create_model(optimizer_type, lr)
    
    state = TrainingState(
        model_name=model_name,
        model=model,
        scaler=scaler,
        metric=metric,
        dataset=dataset,
        dataset_iter=iter(dataset)
    )
    
    training_states[model_name] = state
    active_model_name = model_name
    
    print(f'模型创建成功，当前 training_states: {list(training_states.keys())}')
    print(f'发送 model_created 事件给当前客户端')
    
    emit('model_created', {
        'name': model_name,
        'optimizer': optimizer_type,
        'lr': lr
    })


@socketio.on('start_training')
def handle_start_training(data):
    global training_states
    
    model_name = data.get('model_name', active_model_name)
    state = training_states.get(model_name)
    
    if not state:
        emit('error', {'message': f'Model {model_name} not found'})
        return
    
    if state.is_running:
        emit('error', {'message': f'Model {model_name} is already running'})
        return
    
    state.is_running = True
    socketio.start_background_task(training_loop, model_name)
    emit('training_started', {'model_name': model_name})


@socketio.on('pause_training')
def handle_pause_training(data):
    global training_states
    
    model_name = data.get('model_name', active_model_name)
    state = training_states.get(model_name)
    
    if not state:
        emit('error', {'message': f'Model {model_name} not found'})
        return
    
    state.is_running = False
    emit('training_paused', {'model_name': model_name})


@socketio.on('switch_model')
def handle_switch_model(data):
    global active_model_name
    
    model_name = data.get('model_name')
    if model_name not in training_states:
        emit('error', {'message': f'Model {model_name} not found'})
        return
    
    active_model_name = model_name
    state = training_states[model_name]
    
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
    socketio.run(app, debug=False, host='0.0.0.0', port=5001)
