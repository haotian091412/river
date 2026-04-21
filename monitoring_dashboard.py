#!/usr/bin/env python3
from __future__ import annotations

import math
import random
import threading
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Callable

try:
    from river import stats, utils
    RIVER_AVAILABLE = True
except ImportError:
    RIVER_AVAILABLE = False
    print("Warning: River not available, using fallback implementations")


@dataclass
class MetricConfig:
    name: str
    base_value: float
    variance: float
    min_value: float = 0.0
    max_value: float = float('inf')
    anomaly_probability: float = 0.05
    anomaly_multiplier: float = 3.0


class FallbackMean:
    def __init__(self):
        self.n = 0
        self._mean = 0.0
    
    def update(self, x, w=1.0):
        self.n += w
        self._mean += (w / self.n) * (x - self._mean)
    
    def revert(self, x, w=1.0):
        self.n -= w
        if self.n < 0:
            raise ValueError("Cannot go below 0")
        elif self.n == 0:
            self._mean = 0.0
        else:
            self._mean -= (w / self.n) * (x - self._mean)
    
    def get(self):
        return self._mean


class FallbackVar:
    def __init__(self, ddof=1):
        self.ddof = ddof
        self.mean = FallbackMean()
        self._S = 0
    
    @property
    def n(self):
        return self.mean.n
    
    def update(self, x, w=1.0):
        mean_old = self.mean._mean
        self.mean.update(x, w)
        mean_new = self.mean._mean
        self._S += w * (x - mean_old) * (x - mean_new)
    
    def revert(self, x, w=1.0):
        mean_old = self.mean._mean
        self.mean.revert(x, w)
        mean_new = self.mean._mean
        self._S -= w * (x - mean_old) * (x - mean_new)
    
    def get(self):
        if self.n > self.ddof:
            return self._S / (self.n - self.ddof)
        return 0.0


class FallbackRolling:
    def __init__(self, obj, window_size: int):
        self.obj = obj
        self._window_size = window_size
        self.window = []
    
    @property
    def window_size(self) -> int:
        return self._window_size
    
    def update(self, *args, **kwargs):
        if len(self.window) == self._window_size:
            old = self.window[0]
            self.obj.revert(*old[0], **old[1])
        self.obj.update(*args, **kwargs)
        self.window.append((args, kwargs))
        if len(self.window) > self._window_size:
            self.window.pop(0)
    
    def get(self):
        return self.obj.get()


class FallbackRollingQuantile:
    def __init__(self, q: float, window_size: int):
        self.q = q
        self.window_size = window_size
        self.window = []
    
    def update(self, x):
        self.window.append(x)
        if len(self.window) > self.window_size:
            self.window.pop(0)
    
    def get(self):
        if not self.window:
            return None
        sorted_window = sorted(self.window)
        index = int(len(sorted_window) * self.q)
        return sorted_window[min(index, len(sorted_window) - 1)]


@dataclass
class MetricStats:
    name: str
    rolling_mean: any
    rolling_var: any
    rolling_p95: any
    history: List[Dict] = field(default_factory=list)
    window_size: int = 100


class MetricCollector:
    def __init__(self, window_size: int = 100, history_size: int = 1000):
        self.window_size = window_size
        self.history_size = history_size
        self.metrics: Dict[str, MetricStats] = {}
        self._initialize_default_metrics()

    def _initialize_default_metrics(self):
        self.register_metric("latency")
        self.register_metric("qps")
        self.register_metric("error_rate")

    def register_metric(self, name: str):
        if name not in self.metrics:
            if RIVER_AVAILABLE:
                self.metrics[name] = MetricStats(
                    name=name,
                    rolling_mean=utils.Rolling(stats.Mean(), window_size=self.window_size),
                    rolling_var=utils.Rolling(stats.Var(), window_size=self.window_size),
                    rolling_p95=stats.RollingQuantile(q=0.95, window_size=self.window_size),
                    window_size=self.window_size,
                )
            else:
                self.metrics[name] = MetricStats(
                    name=name,
                    rolling_mean=FallbackRolling(FallbackMean(), window_size=self.window_size),
                    rolling_var=FallbackRolling(FallbackVar(), window_size=self.window_size),
                    rolling_p95=FallbackRollingQuantile(q=0.95, window_size=self.window_size),
                    window_size=self.window_size,
                )

    def update(self, metric_name: str, value: float, timestamp: Optional[float] = None):
        if timestamp is None:
            timestamp = time.time()

        if metric_name not in self.metrics:
            self.register_metric(metric_name)

        metric_stats = self.metrics[metric_name]
        metric_stats.rolling_mean.update(value)
        metric_stats.rolling_var.update(value)
        metric_stats.rolling_p95.update(value)

        metric_stats.history.append({
            "timestamp": timestamp,
            "value": value,
            "mean": metric_stats.rolling_mean.get(),
            "variance": metric_stats.rolling_var.get(),
            "p95": metric_stats.rolling_p95.get() or 0.0,
        })

        if len(metric_stats.history) > self.history_size:
            metric_stats.history = metric_stats.history[-self.history_size:]

    def get_stats(self, metric_name: str) -> Dict:
        if metric_name not in self.metrics:
            return {}

        metric_stats = self.metrics[metric_name]
        return {
            "name": metric_name,
            "mean": metric_stats.rolling_mean.get(),
            "variance": metric_stats.rolling_var.get(),
            "p95": metric_stats.rolling_p95.get() or 0.0,
            "count": len(metric_stats.history),
        }

    def get_all_stats(self) -> Dict[str, Dict]:
        return {name: self.get_stats(name) for name in self.metrics}

    def get_history(self, metric_name: str, limit: int = 100) -> List[Dict]:
        if metric_name not in self.metrics:
            return []
        
        history = self.metrics[metric_name].history
        if limit:
            return history[-limit:]
        return history

    def get_all_history(self, limit: int = 100) -> Dict[str, List[Dict]]:
        return {name: self.get_history(name, limit) for name in self.metrics}


class DataSimulator:
    def __init__(self, seed: Optional[int] = None):
        if seed is not None:
            random.seed(seed)
        
        self.metric_configs: Dict[str, MetricConfig] = {}
        self._initialize_default_metrics()

    def _initialize_default_metrics(self):
        self.register_metric(MetricConfig(
            name="latency",
            base_value=50.0,
            variance=20.0,
            min_value=1.0,
            max_value=500.0,
            anomaly_probability=0.15,
            anomaly_multiplier=3.0,
        ))
        
        self.register_metric(MetricConfig(
            name="qps",
            base_value=1000.0,
            variance=200.0,
            min_value=100.0,
            max_value=5000.0,
            anomaly_probability=0.10,
            anomaly_multiplier=0.3,
        ))
        
        self.register_metric(MetricConfig(
            name="error_rate",
            base_value=0.02,
            variance=0.01,
            min_value=0.0,
            max_value=1.0,
            anomaly_probability=0.08,
            anomaly_multiplier=5.0,
        ))

    def register_metric(self, config: MetricConfig):
        self.metric_configs[config.name] = config

    def generate_metric(self, metric_name: str) -> float:
        if metric_name not in self.metric_configs:
            raise ValueError(f"Unknown metric: {metric_name}")
        
        config = self.metric_configs[metric_name]
        
        if random.random() < config.anomaly_probability:
            if metric_name == "latency":
                value = config.base_value * config.anomaly_multiplier + random.gauss(0, config.variance)
            elif metric_name == "qps":
                value = config.base_value * config.anomaly_multiplier + random.gauss(0, config.variance)
            else:
                value = config.base_value * config.anomaly_multiplier + random.gauss(0, config.variance)
        else:
            value = config.base_value + random.gauss(0, config.variance)
        
        value = max(config.min_value, min(config.max_value, value))
        return value

    def generate_all_metrics(self) -> Dict[str, float]:
        return {name: self.generate_metric(name) for name in self.metric_configs}

    def stream(self, interval: float = 1.0, callback: Optional[Callable] = None):
        while True:
            metrics = self.generate_all_metrics()
            timestamp = time.time()
            
            if callback:
                callback(metrics, timestamp)
            
            time.sleep(interval)


@dataclass
class AnomalyThreshold:
    metric_name: str
    mean_threshold: float = 2.0
    variance_threshold: float = 3.0
    p95_threshold: float = 2.5
    min_samples: int = 10


@dataclass
class AnomalyResult:
    metric_name: str
    is_anomaly: bool
    reason: str
    current_value: float
    mean: float
    variance: float
    p95: float
    z_score: Optional[float] = None


class AnomalyDetector:
    def __init__(self):
        self.thresholds: Dict[str, AnomalyThreshold] = {}
        self._initialize_default_thresholds()

    def _initialize_default_thresholds(self):
        self.register_threshold(AnomalyThreshold(
            metric_name="latency",
            mean_threshold=1.5,
            variance_threshold=2.0,
            p95_threshold=1.5,
            min_samples=5,
        ))
        
        self.register_threshold(AnomalyThreshold(
            metric_name="qps",
            mean_threshold=1.5,
            variance_threshold=2.0,
            p95_threshold=1.5,
            min_samples=5,
        ))
        
        self.register_threshold(AnomalyThreshold(
            metric_name="error_rate",
            mean_threshold=1.5,
            variance_threshold=2.0,
            p95_threshold=1.5,
            min_samples=5,
        ))

    def register_threshold(self, threshold: AnomalyThreshold):
        self.thresholds[threshold.metric_name] = threshold

    def detect(self, metric_name: str, current_value: float, stats: Dict) -> AnomalyResult:
        if metric_name not in self.thresholds:
            return AnomalyResult(
                metric_name=metric_name,
                is_anomaly=False,
                reason="No threshold configured for this metric",
                current_value=current_value,
                mean=stats.get('mean', 0),
                variance=stats.get('variance', 0),
                p95=stats.get('p95', 0),
            )
        
        threshold = self.thresholds[metric_name]
        mean = stats.get('mean', 0)
        variance = stats.get('variance', 0)
        p95 = stats.get('p95', 0)
        count = stats.get('count', 0)
        
        if count < threshold.min_samples:
            return AnomalyResult(
                metric_name=metric_name,
                is_anomaly=False,
                reason=f"Insufficient samples: {count} < {threshold.min_samples}",
                current_value=current_value,
                mean=mean,
                variance=variance,
                p95=p95,
            )
        
        std_dev = math.sqrt(variance) if variance > 0 else 1.0
        z_score = abs(current_value - mean) / std_dev if std_dev > 0 else 0
        
        is_anomaly = False
        reasons = []
        
        if z_score > threshold.mean_threshold:
            is_anomaly = True
            reasons.append(f"Z-score {z_score:.2f} exceeds threshold {threshold.mean_threshold}")
        
        if current_value > p95 * threshold.p95_threshold and p95 > 0:
            is_anomaly = True
            reasons.append(f"Value {current_value:.2f} exceeds P95 {p95:.2f} by factor {threshold.p95_threshold}")
        
        return AnomalyResult(
            metric_name=metric_name,
            is_anomaly=is_anomaly,
            reason="; ".join(reasons) if reasons else "Normal",
            current_value=current_value,
            mean=mean,
            variance=variance,
            p95=p95,
            z_score=z_score,
        )

    def detect_all(self, metrics: Dict[str, float], all_stats: Dict[str, Dict]) -> Dict[str, AnomalyResult]:
        results = {}
        for metric_name, value in metrics.items():
            if metric_name in all_stats:
                results[metric_name] = self.detect(metric_name, value, all_stats[metric_name])
        return results


try:
    from flask import Flask, jsonify, render_template_string, request
    from flask_cors import CORS
    FLASK_AVAILABLE = True
except ImportError:
    FLASK_AVAILABLE = False
    print("Warning: Flask not available, server mode disabled")


HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>River 监控 Dashboard</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <script src="https://cdn.tailwindcss.com"></script>
    <style>
        .metric-card {
            transition: all 0.3s ease;
        }
        .metric-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 25px rgba(0, 0, 0, 0.1);
        }
        .anomaly {
            animation: pulse 1s infinite;
        }
        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.7; }
        }
        .chart-container {
            position: relative;
            height: 300px;
        }
    </style>
</head>
<body class="bg-gray-100 min-h-screen">
    <div class="container mx-auto px-4 py-8">
        <div class="mb-8">
            <div class="flex justify-between items-center">
                <div>
                    <h1 class="text-3xl font-bold text-gray-800">River 监控 Dashboard</h1>
                    <p class="text-gray-600 mt-2">实时监控数据流指标</p>
                </div>
                <div class="flex gap-3">
                    <button id="startBtn" class="bg-green-500 hover:bg-green-600 text-white px-6 py-2 rounded-lg font-medium transition-colors">
                        开始模拟
                    </button>
                    <button id="stopBtn" class="bg-red-500 hover:bg-red-600 text-white px-6 py-2 rounded-lg font-medium transition-colors opacity-50 cursor-not-allowed" disabled>
                        停止模拟
                    </button>
                </div>
            </div>
        </div>

        <div class="mb-6">
            <div id="statusMessage" class="bg-blue-50 border border-blue-200 text-blue-700 px-4 py-3 rounded-lg">
                状态: 等待开始模拟...
            </div>
        </div>

        <div id="anomalyAlerts" class="mb-6 hidden">
            <div class="bg-red-50 border border-red-200 rounded-lg p-4">
                <h3 class="text-red-800 font-semibold mb-2">⚠️ 异常检测</h3>
                <div id="anomalyDetails" class="text-red-700 text-sm"></div>
            </div>
        </div>

        <div class="grid grid-cols-1 md:grid-cols-3 gap-6 mb-8">
            <div id="latencyCard" class="metric-card bg-white rounded-xl shadow-md p-6">
                <div class="flex justify-between items-start mb-4">
                    <div>
                        <h3 class="text-lg font-semibold text-gray-700">延迟 (Latency)</h3>
                        <p class="text-sm text-gray-500">响应时间</p>
                    </div>
                    <div class="bg-blue-100 text-blue-600 p-2 rounded-lg">
                        <svg xmlns="http://www.w3.org/2000/svg" class="h-6 w-6" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 8v4l3 3m6-3a9 9 0 11-18 0 9 9 0 0118 0z" />
                        </svg>
                    </div>
                </div>
                <div class="space-y-3">
                    <div class="flex justify-between items-center">
                        <span class="text-gray-500 text-sm">当前值</span>
                        <span id="latencyCurrent" class="text-xl font-bold text-gray-800">-</span>
                    </div>
                    <div class="flex justify-between items-center">
                        <span class="text-gray-500 text-sm">Rolling Mean</span>
                        <span id="latencyMean" class="text-lg font-medium text-blue-600">-</span>
                    </div>
                    <div class="flex justify-between items-center">
                        <span class="text-gray-500 text-sm">Variance</span>
                        <span id="latencyVariance" class="text-lg font-medium text-purple-600">-</span>
                    </div>
                    <div class="flex justify-between items-center">
                        <span class="text-gray-500 text-sm">P95</span>
                        <span id="latencyP95" class="text-lg font-medium text-green-600">-</span>
                    </div>
                </div>
            </div>

            <div id="qpsCard" class="metric-card bg-white rounded-xl shadow-md p-6">
                <div class="flex justify-between items-start mb-4">
                    <div>
                        <h3 class="text-lg font-semibold text-gray-700">QPS</h3>
                        <p class="text-sm text-gray-500">每秒查询率</p>
                    </div>
                    <div class="bg-green-100 text-green-600 p-2 rounded-lg">
                        <svg xmlns="http://www.w3.org/2000/svg" class="h-6 w-6" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 10V3L4 14h7v7l9-11h-7z" />
                        </svg>
                    </div>
                </div>
                <div class="space-y-3">
                    <div class="flex justify-between items-center">
                        <span class="text-gray-500 text-sm">当前值</span>
                        <span id="qpsCurrent" class="text-xl font-bold text-gray-800">-</span>
                    </div>
                    <div class="flex justify-between items-center">
                        <span class="text-gray-500 text-sm">Rolling Mean</span>
                        <span id="qpsMean" class="text-lg font-medium text-blue-600">-</span>
                    </div>
                    <div class="flex justify-between items-center">
                        <span class="text-gray-500 text-sm">Variance</span>
                        <span id="qpsVariance" class="text-lg font-medium text-purple-600">-</span>
                    </div>
                    <div class="flex justify-between items-center">
                        <span class="text-gray-500 text-sm">P95</span>
                        <span id="qpsP95" class="text-lg font-medium text-green-600">-</span>
                    </div>
                </div>
            </div>

            <div id="errorRateCard" class="metric-card bg-white rounded-xl shadow-md p-6">
                <div class="flex justify-between items-start mb-4">
                    <div>
                        <h3 class="text-lg font-semibold text-gray-700">错误率 (Error Rate)</h3>
                        <p class="text-sm text-gray-500">请求失败率</p>
                    </div>
                    <div class="bg-red-100 text-red-600 p-2 rounded-lg">
                        <svg xmlns="http://www.w3.org/2000/svg" class="h-6 w-6" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
                        </svg>
                    </div>
                </div>
                <div class="space-y-3">
                    <div class="flex justify-between items-center">
                        <span class="text-gray-500 text-sm">当前值</span>
                        <span id="errorRateCurrent" class="text-xl font-bold text-gray-800">-</span>
                    </div>
                    <div class="flex justify-between items-center">
                        <span class="text-gray-500 text-sm">Rolling Mean</span>
                        <span id="errorRateMean" class="text-lg font-medium text-blue-600">-</span>
                    </div>
                    <div class="flex justify-between items-center">
                        <span class="text-gray-500 text-sm">Variance</span>
                        <span id="errorRateVariance" class="text-lg font-medium text-purple-600">-</span>
                    </div>
                    <div class="flex justify-between items-center">
                        <span class="text-gray-500 text-sm">P95</span>
                        <span id="errorRateP95" class="text-lg font-medium text-green-600">-</span>
                    </div>
                </div>
            </div>
        </div>

        <div class="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-8">
            <div class="bg-white rounded-xl shadow-md p-6">
                <h3 class="text-lg font-semibold text-gray-700 mb-4">延迟趋势图</h3>
                <div class="chart-container">
                    <canvas id="latencyChart"></canvas>
                </div>
            </div>

            <div class="bg-white rounded-xl shadow-md p-6">
                <h3 class="text-lg font-semibold text-gray-700 mb-4">QPS 趋势图</h3>
                <div class="chart-container">
                    <canvas id="qpsChart"></canvas>
                </div>
            </div>

            <div class="bg-white rounded-xl shadow-md p-6">
                <h3 class="text-lg font-semibold text-gray-700 mb-4">错误率趋势图</h3>
                <div class="chart-container">
                    <canvas id="errorRateChart"></canvas>
                </div>
            </div>

            <div class="bg-white rounded-xl shadow-md p-6">
                <h3 class="text-lg font-semibold text-gray-700 mb-4">标准化指标对比</h3>
                <div class="chart-container">
                    <canvas id="comparisonChart"></canvas>
                </div>
            </div>
        </div>
    </div>

    <script>
        let isRunning = false;
        let updateInterval = null;
        
        const maxDataPoints = 50;
        
        const latencyData = { current: [], mean: [], p95: [], labels: [] };
        const qpsData = { current: [], mean: [], p95: [], labels: [] };
        const errorRateData = { current: [], mean: [], p95: [], labels: [] };

        const chartOptions = {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: 'index', intersect: false },
            plugins: {
                legend: { position: 'top' },
                tooltip: { mode: 'index', intersect: false }
            },
            scales: {
                x: { display: true, title: { display: true, text: '时间' } },
                y: { display: true, title: { display: true, text: '值' } }
            }
        };

        const createChart = (canvasId) => new Chart(document.getElementById(canvasId), {
            type: 'line',
            data: {
                labels: [],
                datasets: [
                    { label: '当前值', data: [], borderColor: 'rgb(59, 130, 246)', backgroundColor: 'rgba(59, 130, 246, 0.1)', tension: 0.4, fill: false },
                    { label: 'Rolling Mean', data: [], borderColor: 'rgb(16, 185, 129)', backgroundColor: 'rgba(16, 185, 129, 0.1)', tension: 0.4, fill: false },
                    { label: 'P95', data: [], borderColor: 'rgb(249, 115, 22)', backgroundColor: 'rgba(249, 115, 22, 0.1)', tension: 0.4, fill: false }
                ]
            },
            options: chartOptions
        });

        const latencyChart = createChart('latencyChart');
        const qpsChart = createChart('qpsChart');
        const errorRateChart = createChart('errorRateChart');

        const comparisonChart = new Chart(document.getElementById('comparisonChart'), {
            type: 'line',
            data: {
                labels: [],
                datasets: [
                    { label: '延迟 (标准化)', data: [], borderColor: 'rgb(59, 130, 246)', backgroundColor: 'rgba(59, 130, 246, 0.1)', tension: 0.4, fill: false },
                    { label: 'QPS (标准化)', data: [], borderColor: 'rgb(16, 185, 129)', backgroundColor: 'rgba(16, 185, 129, 0.1)', tension: 0.4, fill: false },
                    { label: '错误率 (标准化)', data: [], borderColor: 'rgb(239, 68, 68)', backgroundColor: 'rgba(239, 68, 68, 0.1)', tension: 0.4, fill: false }
                ]
            },
            options: {
                ...chartOptions,
                scales: {
                    ...chartOptions.scales,
                    y: { ...chartOptions.scales.y, title: { ...chartOptions.scales.y.title, text: '标准化值 (Z-score)' } }
                }
            }
        });

        let latencyMin = Infinity, latencyMax = -Infinity;
        let qpsMin = Infinity, qpsMax = -Infinity;
        let errorRateMin = Infinity, errorRateMax = -Infinity;

        function normalize(value, min, max) { return max === min ? 0 : (value - min) / (max - min); }

        function formatNumber(value, metric) {
            if (value === null || value === undefined) return '-';
            if (metric === 'errorRate') return (value * 100).toFixed(2) + '%';
            if (metric === 'qps') return value.toFixed(0);
            return value.toFixed(2);
        }

        function updateMetricCard(metric, stats) {
            const current = stats.mean !== undefined ? stats.mean : '-';
            document.getElementById(`${metric}Current`).textContent = formatNumber(current, metric);
            document.getElementById(`${metric}Mean`).textContent = formatNumber(stats.mean, metric);
            document.getElementById(`${metric}Variance`).textContent = formatNumber(stats.variance, metric);
            document.getElementById(`${metric}P95`).textContent = formatNumber(stats.p95, metric);
        }

        function updateChartData(chart, dataObj, history, minVal, maxVal) {
            if (history.length > 0) {
                const latest = history[history.length - 1];
                const timeLabel = new Date().toLocaleTimeString();
                
                dataObj.current.push(latest.value);
                dataObj.mean.push(latest.mean);
                dataObj.p95.push(latest.p95);
                dataObj.labels.push(timeLabel);

                if (latest.value < minVal) minVal = latest.value;
                if (latest.value > maxVal) maxVal = latest.value;

                if (dataObj.current.length > maxDataPoints) {
                    dataObj.current.shift();
                    dataObj.mean.shift();
                    dataObj.p95.shift();
                    dataObj.labels.shift();
                }

                chart.data.labels = dataObj.labels;
                chart.data.datasets[0].data = dataObj.current;
                chart.data.datasets[1].data = dataObj.mean;
                chart.data.datasets[2].data = dataObj.p95;
                chart.update('none');
            }
            return { min: minVal, max: maxVal };
        }

        function updateCharts(history, anomalies) {
            const latencyResult = updateChartData(latencyChart, latencyData, history.latency || [], latencyMin, latencyMax);
            latencyMin = latencyResult.min;
            latencyMax = latencyResult.max;

            const qpsResult = updateChartData(qpsChart, qpsData, history.qps || [], qpsMin, qpsMax);
            qpsMin = qpsResult.min;
            qpsMax = qpsResult.max;

            const errorResult = updateChartData(errorRateChart, errorRateData, history.error_rate || [], errorRateMin, errorRateMax);
            errorRateMin = errorResult.min;
            errorRateMax = errorResult.max;

            const comparisonLabels = [];
            const normalizedLatency = [];
            const normalizedQps = [];
            const normalizedErrorRate = [];

            for (let i = 0; i < latencyData.current.length; i++) {
                comparisonLabels.push(latencyData.labels[i]);
                normalizedLatency.push(normalize(latencyData.current[i], latencyMin, latencyMax));
                normalizedQps.push(normalize(qpsData.current[i] || 0, qpsMin, qpsMax));
                normalizedErrorRate.push(normalize(errorRateData.current[i] || 0, errorRateMin, errorRateMax));
            }

            comparisonChart.data.labels = comparisonLabels;
            comparisonChart.data.datasets[0].data = normalizedLatency;
            comparisonChart.data.datasets[1].data = normalizedQps;
            comparisonChart.data.datasets[2].data = normalizedErrorRate;
            comparisonChart.update('none');

            updateAnomalyHighlight(anomalies);
        }

        function updateAnomalyHighlight(anomalies) {
            const anomalyAlerts = document.getElementById('anomalyAlerts');
            const anomalyDetails = document.getElementById('anomalyDetails');
            
            const cards = {
                'latency': document.getElementById('latencyCard'),
                'qps': document.getElementById('qpsCard'),
                'error_rate': document.getElementById('errorRateCard')
            };

            Object.values(cards).forEach(card => {
                card.classList.remove('border-2', 'border-red-500', 'anomaly');
            });

            if (Object.keys(anomalies).length > 0) {
                anomalyAlerts.classList.remove('hidden');
                
                let detailsHtml = '';
                for (const [metric, result] of Object.entries(anomalies)) {
                    detailsHtml += `<div class="mb-2"><strong>${metric}:</strong> ${result.reason}</div>`;
                    
                    const card = cards[metric];
                    if (card) {
                        card.classList.add('border-2', 'border-red-500', 'anomaly');
                    }
                }
                anomalyDetails.innerHTML = detailsHtml;
            } else {
                anomalyAlerts.classList.add('hidden');
            }
        }

        async function fetchStats() {
            try {
                const [statsResponse, historyResponse] = await Promise.all([
                    fetch('/api/stats'),
                    fetch('/api/history?limit=1')
                ]);

                const statsData = await statsResponse.json();
                const historyData = await historyResponse.json();

                if (statsData.stats.latency) updateMetricCard('latency', statsData.stats.latency);
                if (statsData.stats.qps) updateMetricCard('qps', statsData.stats.qps);
                if (statsData.stats.error_rate) updateMetricCard('errorRate', statsData.stats.error_rate);

                updateCharts(historyData.history, statsData.anomalies);
            } catch (error) {
                console.error('Error fetching stats:', error);
            }
        }

        async function startSimulation() {
            try {
                const response = await fetch('/api/start');
                const data = await response.json();
                
                if (data.status === 'started' || data.status === 'already_running') {
                    isRunning = true;
                    document.getElementById('startBtn').disabled = true;
                    document.getElementById('startBtn').classList.add('opacity-50', 'cursor-not-allowed');
                    document.getElementById('stopBtn').disabled = false;
                    document.getElementById('stopBtn').classList.remove('opacity-50', 'cursor-not-allowed');
                    
                    document.getElementById('statusMessage').className = 'bg-green-50 border border-green-200 text-green-700 px-4 py-3 rounded-lg';
                    document.getElementById('statusMessage').textContent = '状态: 模拟正在运行中...';
                    
                    updateInterval = setInterval(fetchStats, 1000);
                }
            } catch (error) {
                console.error('Error starting simulation:', error);
            }
        }

        async function stopSimulation() {
            try {
                const response = await fetch('/api/stop');
                const data = await response.json();
                
                if (data.status === 'stopped' || data.status === 'already_stopped') {
                    isRunning = false;
                    document.getElementById('startBtn').disabled = false;
                    document.getElementById('startBtn').classList.remove('opacity-50', 'cursor-not-allowed');
                    document.getElementById('stopBtn').disabled = true;
                    document.getElementById('stopBtn').classList.add('opacity-50', 'cursor-not-allowed');
                    
                    document.getElementById('statusMessage').className = 'bg-yellow-50 border border-yellow-200 text-yellow-700 px-4 py-3 rounded-lg';
                    document.getElementById('statusMessage').textContent = '状态: 模拟已停止';
                    
                    if (updateInterval) {
                        clearInterval(updateInterval);
                        updateInterval = null;
                    }
                }
            } catch (error) {
                console.error('Error stopping simulation:', error);
            }
        }

        document.getElementById('startBtn').addEventListener('click', startSimulation);
        document.getElementById('stopBtn').addEventListener('click', stopSimulation);
    </script>
</body>
</html>
'''


def create_app():
    if not FLASK_AVAILABLE:
        raise ImportError("Flask is required to run the dashboard server")
    
    app = Flask(__name__)
    CORS(app)

    collector = MetricCollector(window_size=100, history_size=1000)
    simulator = DataSimulator(seed=42)
    detector = AnomalyDetector()

    is_running = False
    simulator_thread = None
    latest_anomalies: dict = {}
    anomaly_timestamps: dict = {}
    ANOMALY_DISPLAY_DURATION = 30  # 异常显示持续时间（秒）

    def run_simulator():
        nonlocal is_running, latest_anomalies, anomaly_timestamps
        
        while is_running:
            metrics = simulator.generate_all_metrics()
            timestamp = time.time()
            
            for metric_name, value in metrics.items():
                collector.update(metric_name, value, timestamp)
            
            all_stats = collector.get_all_stats()
            anomalies = detector.detect_all(metrics, all_stats)
            
            # 记录新的异常
            for metric_name, result in anomalies.items():
                if result.is_anomaly:
                    latest_anomalies[metric_name] = asdict(result)
                    anomaly_timestamps[metric_name] = timestamp
                    print(f"[ANOMALY DETECTED] {metric_name}: {result.reason}")
                    print(f"  Current value: {result.current_value:.2f}, Mean: {result.mean:.2f}, P95: {result.p95:.2f}")
            
            # 移除过期的异常
            current_time = time.time()
            expired_metrics = [
                metric for metric, ts in anomaly_timestamps.items()
                if current_time - ts > ANOMALY_DISPLAY_DURATION
            ]
            for metric in expired_metrics:
                del latest_anomalies[metric]
                del anomaly_timestamps[metric]
                print(f"[ANOMALY EXPIRED] {metric} (displayed for {ANOMALY_DISPLAY_DURATION} seconds)")
            
            time.sleep(1)

    @app.route('/')
    def index():
        return render_template_string(HTML_TEMPLATE)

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
        nonlocal is_running, simulator_thread
        
        if not is_running:
            is_running = True
            simulator_thread = threading.Thread(target=run_simulator, daemon=True)
            simulator_thread.start()
            return jsonify({'status': 'started', 'message': 'Simulation started'})
        
        return jsonify({'status': 'already_running', 'message': 'Simulation is already running'})

    @app.route('/api/stop')
    def stop_simulation():
        nonlocal is_running
        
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

    return app


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == 'server':
        if not FLASK_AVAILABLE:
            print("Error: Flask is required to run the server. Install it with: pip install flask flask-cors")
            sys.exit(1)
        
        app = create_app()
        print("Starting River Monitoring Dashboard...")
        print(f"River available: {RIVER_AVAILABLE}")
        print("Dashboard will be available at: http://localhost:5001")
        app.run(debug=False, host='0.0.0.0', port=5001)
    else:
        print("River Monitoring Dashboard")
        print("=" * 50)
        print(f"River available: {RIVER_AVAILABLE}")
        print(f"Flask available: {FLASK_AVAILABLE}")
        print()
        print("Usage: python monitoring_dashboard.py server")
        print("This will start the web dashboard on http://localhost:5000")
