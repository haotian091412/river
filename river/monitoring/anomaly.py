from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional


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
            mean_threshold=2.0,
            variance_threshold=3.0,
            p95_threshold=2.5,
            min_samples=10,
        ))
        
        self.register_threshold(AnomalyThreshold(
            metric_name="qps",
            mean_threshold=2.0,
            variance_threshold=3.0,
            p95_threshold=2.5,
            min_samples=10,
        ))
        
        self.register_threshold(AnomalyThreshold(
            metric_name="error_rate",
            mean_threshold=2.0,
            variance_threshold=3.0,
            p95_threshold=2.5,
            min_samples=10,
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
