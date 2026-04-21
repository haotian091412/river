from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from river import stats, utils


@dataclass
class MetricStats:
    name: str
    rolling_mean: utils.Rolling
    rolling_var: utils.Rolling
    rolling_p95: stats.RollingQuantile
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
            self.metrics[name] = MetricStats(
                name=name,
                rolling_mean=utils.Rolling(stats.Mean(), window_size=self.window_size),
                rolling_var=utils.Rolling(stats.Var(), window_size=self.window_size),
                rolling_p95=stats.RollingQuantile(q=0.95, window_size=self.window_size),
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
            "p95": metric_stats.rolling_p95.get(),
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
            "p95": metric_stats.rolling_p95.get(),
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
