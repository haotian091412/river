from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Callable, Dict, Optional


@dataclass
class MetricConfig:
    name: str
    base_value: float
    variance: float
    min_value: float = 0.0
    max_value: float = float('inf')
    anomaly_probability: float = 0.05
    anomaly_multiplier: float = 3.0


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
            anomaly_probability=0.05,
            anomaly_multiplier=3.0,
        ))
        
        self.register_metric(MetricConfig(
            name="qps",
            base_value=1000.0,
            variance=200.0,
            min_value=100.0,
            max_value=5000.0,
            anomaly_probability=0.03,
            anomaly_multiplier=0.3,
        ))
        
        self.register_metric(MetricConfig(
            name="error_rate",
            base_value=0.02,
            variance=0.01,
            min_value=0.0,
            max_value=1.0,
            anomaly_probability=0.02,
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
