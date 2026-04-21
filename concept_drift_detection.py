#!/usr/bin/env python3
"""
概念漂移检测工具
使用 River 库的漂移检测功能，模拟数据变化并检测概念漂移
"""

from __future__ import annotations

import os
import sys

script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir in sys.path:
    sys.path.remove(script_dir)

import random
import json
from river import drift, linear_model, preprocessing, compose
from river import metrics


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))


def generate_data(n_samples=2000, drift_point=1000):
    """
    生成模拟数据：前 drift_point 条基本是 label=0，后变成 label=1
    
    参数:
        n_samples: 总样本数
        drift_point: 概念漂移发生的位置
        
    返回:
        X: 特征数据列表
        y: 标签列表
    """
    random.seed(42)
    
    X = []
    y = []
    
    for i in range(n_samples):
        if i < drift_point:
            x = {
                'feature1': random.gauss(0, 1),
                'feature2': random.gauss(0, 1)
            }
            label = 0
        else:
            x = {
                'feature1': random.gauss(2, 1),
                'feature2': random.gauss(2, 1)
            }
            label = 1
        
        X.append(x)
        y.append(label)
    
    return X, y


def moving_average(data, window_size):
    """计算移动平均"""
    result = []
    for i in range(len(data)):
        if i < window_size:
            window = data[:i+1]
        else:
            window = data[i-window_size+1:i+1]
        avg = sum(window) / len(window)
        result.append(avg)
    return result


def concept_drift_detection():
    """
    主函数：执行概念漂移检测
    """
    print("=" * 60)
    print("概念漂移检测工具")
    print("=" * 60)
    
    # 1. 生成数据
    print("\n[1/5] 生成模拟数据...")
    n_samples = 2000
    drift_point = 1000
    X, y = generate_data(n_samples, drift_point)
    print(f"  总样本数: {n_samples}")
    print(f"  概念漂移真实位置: {drift_point}")
    print(f"  前1000条标签: 主要为0")
    print(f"  后1000条标签: 主要为1")
    
    # 2. 初始化模型和漂移检测器
    print("\n[2/5] 初始化模型和漂移检测器...")
    
    # 创建模型：标准化 + 逻辑回归
    model = compose.Pipeline(
        preprocessing.StandardScaler(),
        linear_model.LogisticRegression()
    )
    
    # 初始化漂移检测器 (使用 ADWIN)
    drift_detector = drift.ADWIN(delta=0.002)
    
    # 评估指标
    accuracy = metrics.Accuracy()
    
    # 3. 在线学习和漂移检测
    print("\n[3/5] 开始在线学习和漂移检测...")
    
    losses = []
    drift_points = []
    predictions = []
    
    for i, (x, true_label) in enumerate(zip(X, y)):
        # 预测
        y_pred = model.predict_one(x)
        predictions.append(y_pred)
        
        # 计算误差 (1 表示错误，0 表示正确)
        error = 1 if y_pred != true_label else 0
        losses.append(error)
        
        # 更新指标
        accuracy.update(true_label, y_pred)
        
        # 更新模型
        model.learn_one(x, true_label)
        
        # 更新漂移检测器
        drift_detector.update(error)
        
        # 检查是否检测到漂移
        if drift_detector.drift_detected:
            drift_points.append(i)
            print(f"\n  [WARNING] 检测到概念漂移! 位置: {i}")
            print(f"            当前准确率: {accuracy.get():.4f}")
    
    # 4. 结果分析
    print("\n[4/5] 结果分析...")
    print(f"  检测到的漂移点: {drift_points}")
    print(f"  最终准确率: {accuracy.get():.4f}")
    
    # 5. 可视化
    print("\n[5/5] 生成可视化图表...")
    plot_results(losses, drift_points, drift_point, n_samples)
    
    # 6. 断言检测到的漂移点在 900~1200 之间
    print("\n" + "=" * 60)
    print("验证结果")
    print("=" * 60)
    
    if drift_points:
        first_drift = drift_points[0]
        print(f"\n第一个检测到的漂移点: {first_drift}")
        print(f"期望范围: 900 ~ 1200")
        
        # 断言
        try:
            assert 900 <= first_drift <= 1200, f"漂移点 {first_drift} 不在期望范围 [900, 1200] 内"
            print(f"\n✅ 检测成功! 漂移点 {first_drift} 在期望范围内")
            print("   概念漂移检测工具运行正常!")
        except AssertionError as e:
            print(f"\n❌ 检测失败: {e}")
            raise
    else:
        print("\n❌ 未检测到任何漂移点!")
        raise AssertionError("未检测到任何漂移点")
    
    # 输出最终结果
    print(f"\n最终结果: 第一个概念漂移检测点 = {drift_points[0] if drift_points else None}")
    
    return drift_points


def plot_results(losses, drift_points, true_drift_point, n_samples):
    """
    绘制 loss 曲线并标出漂移位置
    使用简单的文本图表和 JSON 数据导出
    
    参数:
        losses: 误差列表
        drift_points: 检测到的漂移点列表
        true_drift_point: 真实漂移位置
        n_samples: 总样本数
    """
    # 计算移动平均误差 (用于平滑曲线)
    window_size = 50
    moving_avg = moving_average(losses, window_size)
    
    # 打印文本图表
    print("\n" + "-" * 60)
    print("Loss 曲线概览 (移动平均)")
    print("-" * 60)
    
    # 打印关键点的 loss 值
    key_points = [0, 500, 900, 1000, 1100, 1500, 1999]
    print(f"\n{'样本索引':<12} {'移动平均 Loss':<15} {'备注'}")
    print("-" * 50)
    
    for idx in key_points:
        if idx < len(moving_avg):
            loss_val = moving_avg[idx]
            remark = ""
            if idx == true_drift_point:
                remark = " <- 真实漂移位置"
            if idx in drift_points:
                remark = " <- 检测到漂移"
            print(f"{idx:<12} {loss_val:<15.4f} {remark}")
    
    # 打印检测到的漂移点详细信息
    if drift_points:
        print(f"\n检测到的漂移点详情:")
        for i, dp in enumerate(drift_points):
            if dp < len(moving_avg):
                print(f"  漂移 #{i+1}: 位置 {dp}, Loss = {moving_avg[dp]:.4f}")
    
    # 导出数据为 JSON，方便后续可视化
    output_data = {
        "n_samples": n_samples,
        "true_drift_point": true_drift_point,
        "detected_drift_points": drift_points,
        "losses": losses[::10],
        "moving_average": moving_avg[::10],
        "sample_indices": list(range(0, n_samples, 10))
    }
    
    json_path = os.path.join(CURRENT_DIR, 'drift_detection_data.json')
    with open(json_path, 'w') as f:
        json.dump(output_data, f, indent=2)
    print(f"\n数据已导出到: {json_path}")
    
    # 生成简单的 HTML 可视化
    html_path = os.path.join(CURRENT_DIR, 'drift_detection_plot.html')
    generate_html_plot(losses, moving_avg, drift_points, true_drift_point, n_samples, html_path)
    print(f"HTML 图表已保存到: {html_path}")
    
    print("\n" + "-" * 60)


def generate_html_plot(losses, moving_avg, drift_points, true_drift_point, n_samples, output_path):
    """
    生成 HTML 可视化图表
    """
    # 采样数据点以减少文件大小
    sample_step = max(1, n_samples // 500)
    sampled_indices = list(range(0, n_samples, sample_step))
    sampled_losses = [losses[i] for i in sampled_indices]
    sampled_moving_avg = [moving_avg[i] for i in sampled_indices]
    
    # 准备 JavaScript 数据
    js_data = {
        "indices": sampled_indices,
        "losses": sampled_losses,
        "movingAvg": sampled_moving_avg,
        "trueDrift": true_drift_point,
        "detectedDrifts": drift_points
    }
    
    first_drift = drift_points[0] if drift_points else None
    success_message = ""
    if first_drift and 900 <= first_drift <= 1200:
        success_message = f'''<div class="info-box success">
            <strong>✅ 检测成功!</strong><br>
            第一个漂移点 {first_drift} 在期望范围 [900, 1200] 内
        </div>'''
    elif not first_drift:
        success_message = '''<div class="info-box warning">
            <strong>⚠️ 检测结果</strong><br>
            未检测到漂移点或漂移点不在期望范围内
        </div>'''
    else:
        success_message = f'''<div class="info-box warning">
            <strong>⚠️ 检测结果</strong><br>
            第一个漂移点 {first_drift} 不在期望范围 [900, 1200] 内
        </div>'''
    
    html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>概念漂移检测 - Loss 曲线</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            margin: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #333;
            text-align: center;
        }}
        .info-box {{
            background: #e8f4f8;
            border-left: 4px solid #2196F3;
            padding: 15px;
            margin: 20px 0;
            border-radius: 4px;
        }}
        .success {{
            background: #e8f5e9;
            border-left-color: #4CAF50;
        }}
        .warning {{
            background: #fff3e0;
            border-left-color: #FF9800;
        }}
        .chart-container {{
            position: relative;
            height: 400px;
            margin: 20px 0;
        }}
        .legend {{
            display: flex;
            justify-content: center;
            gap: 20px;
            margin: 20px 0;
            flex-wrap: wrap;
        }}
        .legend-item {{
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        .legend-color {{
            width: 20px;
            height: 4px;
            border-radius: 2px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>概念漂移检测 - Loss 曲线</h1>
        
        <div class="info-box">
            <strong>实验参数:</strong><br>
            总样本数: {n_samples}<br>
            真实漂移位置: {true_drift_point}<br>
            检测到的漂移点: {drift_points if drift_points else '无'}
        </div>
        
        <div class="chart-container">
            <canvas id="lossChart"></canvas>
        </div>
        
        <div class="legend">
            <div class="legend-item">
                <div class="legend-color" style="background: rgba(173, 216, 230, 0.5);"></div>
                <span>原始误差点</span>
            </div>
            <div class="legend-item">
                <div class="legend-color" style="background: rgb(54, 162, 235);"></div>
                <span>移动平均 (窗口=50)</span>
            </div>
            <div class="legend-item">
                <div class="legend-color" style="background: rgb(76, 175, 80);"></div>
                <span>真实漂移位置</span>
            </div>
            <div class="legend-item">
                <div class="legend-color" style="background: rgb(255, 99, 132);"></div>
                <span>检测到的漂移点</span>
            </div>
        </div>
        
        {success_message}
    </div>
    
    <script>
        const data = {json.dumps(js_data)};
        
        const ctx = document.getElementById('lossChart').getContext('2d');
        
        // 准备数据集
        const datasets = [];
        
        // 原始误差点
        datasets.push({{
            label: '原始误差 (1=错误, 0=正确)',
            data: data.losses.map((v, i) => ({{x: data.indices[i], y: v}})),
            backgroundColor: 'rgba(173, 216, 230, 0.3)',
            borderColor: 'rgba(173, 216, 230, 0.8)',
            borderWidth: 1,
            pointRadius: 2,
            showLine: false,
            type: 'scatter'
        }});
        
        // 移动平均曲线
        datasets.push({{
            label: '移动平均 (窗口=50)',
            data: data.movingAvg.map((v, i) => ({{x: data.indices[i], y: v}})),
            borderColor: 'rgb(54, 162, 235)',
            borderWidth: 2,
            pointRadius: 0,
            fill: false,
            tension: 0.1
        }});
        
        const chart = new Chart(ctx, {{
            type: 'line',
            data: {{
                datasets: datasets
            }},
            options: {{
                responsive: true,
                maintainAspectRatio: false,
                interaction: {{
                    mode: 'index',
                    intersect: false,
                }},
                plugins: {{
                    title: {{
                        display: true,
                        text: '概念漂移检测 - Loss 曲线'
                    }},
                    tooltip: {{
                        callbacks: {{
                            label: function(context) {{
                                let label = context.dataset.label || '';
                                if (label) {{
                                    label += ': ';
                                }}
                                if (context.parsed.y !== null) {{
                                    label += context.parsed.y.toFixed(4);
                                }}
                                return label;
                            }}
                        }}
                    }}
                }},
                scales: {{
                    x: {{
                        type: 'linear',
                        position: 'bottom',
                        title: {{
                            display: true,
                            text: '样本索引'
                        }}
                    }},
                    y: {{
                        title: {{
                            display: true,
                            text: '误差'
                        }},
                        min: -0.1,
                        max: 1.1
                    }}
                }}
            }}
        }});
        
        // 添加垂直线标记
        const originalDraw = chart.draw;
        chart.draw = function() {{
            originalDraw.apply(this, arguments);
            
            const ctx = this.ctx;
            const chartArea = this.chartArea;
            
            // 绘制真实漂移位置
            ctx.save();
            ctx.beginPath();
            const trueX = this.scales.x.getPixelForValue(data.trueDrift);
            ctx.moveTo(trueX, chartArea.top);
            ctx.lineTo(trueX, chartArea.bottom);
            ctx.lineWidth = 2;
            ctx.strokeStyle = 'rgb(76, 175, 80)';
            ctx.setLineDash([5, 5]);
            ctx.stroke();
            ctx.setLineDash([]);
            
            // 添加标签
            ctx.fillStyle = 'rgb(76, 175, 80)';
            ctx.font = '12px sans-serif';
            ctx.fillText(`真实漂移 (${{data.trueDrift}})`, trueX + 5, chartArea.top + 15);
            
            // 绘制检测到的漂移点
            data.detectedDrifts.forEach((dp, index) => {{
                const driftX = this.scales.x.getPixelForValue(dp);
                ctx.beginPath();
                ctx.moveTo(driftX, chartArea.top);
                ctx.lineTo(driftX, chartArea.bottom);
                ctx.lineWidth = 2;
                ctx.strokeStyle = 'rgb(255, 99, 132)';
                ctx.stroke();
                
                // 添加标签
                ctx.fillStyle = 'rgb(255, 99, 132)';
                ctx.fillText(`检测漂移 #${{index + 1}} (${{dp}})`, driftX + 5, chartArea.top + 35 + index * 20);
                
                // 在曲线上标记点
                const yValue = data.movingAvg[data.indices.findIndex(i => i >= dp) || data.indices.length - 1];
                const yPixel = this.scales.y.getPixelForValue(yValue);
                ctx.beginPath();
                ctx.arc(driftX, yPixel, 6, 0, 2 * Math.PI);
                ctx.fillStyle = 'rgb(255, 99, 132)';
                ctx.fill();
            }});
            
            ctx.restore();
        }};
        
        chart.update();
    </script>
</body>
</html>
"""
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)


if __name__ == "__main__":
    concept_drift_detection()
