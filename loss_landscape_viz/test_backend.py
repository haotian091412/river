from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

print("=" * 60)
print("测试 River 模型训练功能")
print("=" * 60)

print("\n[1] 导入 River 模块...")
try:
    from river import datasets, linear_model, optim, preprocessing, metrics
    print("    ✓ 成功导入 River 模块")
except Exception as e:
    print(f"    ✗ 导入失败: {e}")
    sys.exit(1)

print("\n[2] 创建模型...")
try:
    optimizer = optim.SGD(0.01)
    scaler = preprocessing.StandardScaler()
    model = linear_model.LogisticRegression(optimizer=optimizer)
    metric = metrics.Accuracy()
    print("    ✓ 成功创建 LogisticRegression 模型")
except Exception as e:
    print(f"    ✗ 创建模型失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n[3] 加载数据集...")
try:
    dataset = datasets.Phishing()
    dataset_iter = iter(dataset)
    print("    ✓ 成功加载 Phishing 数据集")
except Exception as e:
    print(f"    ✗ 加载数据集失败: {e}")
    sys.exit(1)

print("\n[4] 测试训练循环 (10 steps)...")
history = []

for i in range(10):
    try:
        x, y_true = next(dataset_iter)
        
        scaler.learn_one(x)
        x_scaled = scaler.transform_one(x)
        
        y_pred_label = model.predict_one(x_scaled)
        metric.update(y_true, y_pred_label)
        
        weights = dict(model.weights)
        weights['_intercept'] = model.intercept
        
        raw_pred = model._raw_dot_one(x_scaled)
        loss = model.loss(y_true, raw_pred)
        
        model.learn_one(x_scaled, y_true)
        
        step_data = {
            'step': i,
            'loss': float(loss),
            'accuracy': float(metric.get()),
            'weights': {k: float(v) for k, v in weights.items()}
        }
        history.append(step_data)
        
        print(f"    Step {i}: loss={loss:.4f}, accuracy={metric.get():.4f}")
        
    except Exception as e:
        print(f"    ✗ Step {i} 失败: {e}")
        import traceback
        traceback.print_exc()
        break

print(f"\n[5] 检查权重数量...")
if history:
    last_weights = history[-1]['weights']
    print(f"    ✓ 权重数量: {len(last_weights)}")
    print(f"    权重键: {list(last_weights.keys())[:5]}...")
    
    weight_keys = [k for k in last_weights.keys() if k != '_intercept']
    print(f"    非 intercept 权重数量: {len(weight_keys)}")
    
    if len(weight_keys) >= 2:
        print(f"    ✓ 有足够的权重参数用于 3D 可视化")
    else:
        print(f"    ⚠ 权重数量不足，可能无法可视化")

print("\n[6] 测试 loss surface 计算...")
if history and len(weight_keys) >= 2:
    try:
        center_weights = last_weights
        w1_key, w2_key = weight_keys[0], weight_keys[1]
        w1_center = center_weights[w1_key]
        w2_center = center_weights[w2_key]
        
        print(f"    使用权重: {w1_key}={w1_center:.4f}, {w2_key}={w2_center:.4f}")
        
        grid_size = 10
        range_factor = 2.0
        range_val = max(abs(w1_center), abs(w2_center), 0.1) * range_factor
        
        w1_grid = np.linspace(w1_center - range_val, w1_center + range_val, grid_size)
        w2_grid = np.linspace(w2_center - range_val, w2_center + range_val, grid_size)
        
        W1, W2 = np.meshgrid(w1_grid, w2_grid)
        loss_surface = np.zeros_like(W1)
        
        x, y_true = next(dataset_iter)
        scaler.learn_one(x)
        x_scaled = scaler.transform_one(x)
        
        intercept = center_weights.get('_intercept', 0.0)
        
        for i in range(grid_size):
            for j in range(grid_size):
                raw_pred = intercept
                
                for key, val in center_weights.items():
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
        
        print(f"    ✓ Loss surface 计算成功")
        print(f"    Loss 范围: {loss_surface.min():.4f} ~ {loss_surface.max():.4f}")
        
    except Exception as e:
        print(f"    ✗ Loss surface 计算失败: {e}")
        import traceback
        traceback.print_exc()

print("\n" + "=" * 60)
print("测试完成！")
print("=" * 60)

if len(history) > 0:
    print(f"\n摘要:")
    print(f"  - 成功训练步数: {len(history)}")
    print(f"  - 最终 Loss: {history[-1]['loss']:.4f}")
    print(f"  - 最终准确率: {history[-1]['accuracy']:.4f}")
    print(f"  - 权重参数数量: {len(last_weights)}")
else:
    print("\n✗ 训练失败！")
