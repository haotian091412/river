from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from river import anomaly, compose, preprocessing


@dataclass
class AnomalyResult:
    timestamp: datetime
    cpu_usage: float
    memory_usage: float
    request_count: float
    anomaly_score: float
    is_anomaly: bool
    id: int = 0


class AnomalyDetector:
    def __init__(
        self,
        n_trees: int = 10,
        height: int = 8,
        window_size: int = 250,
        anomaly_threshold: float = 0.6,
        seed: Optional[int] = None,
    ):
        self.anomaly_threshold = anomaly_threshold
        self._id_counter = 0

        limits = {
            "cpu_usage": (0.0, 100.0),
            "memory_usage": (0.0, 100.0),
            "request_count": (0.0, 10000.0),
        }

        self.model = compose.Pipeline(
            preprocessing.MinMaxScaler(),
            anomaly.HalfSpaceTrees(
                n_trees=n_trees,
                height=height,
                window_size=window_size,
                limits={
                    "cpu_usage": (0.0, 1.0),
                    "memory_usage": (0.0, 1.0),
                    "request_count": (0.0, 1.0),
                },
                seed=seed,
            ),
        )

    def _next_id(self) -> int:
        self._id_counter += 1
        return self._id_counter

    def process(
        self,
        cpu_usage: float,
        memory_usage: float,
        request_count: float,
        timestamp: Optional[datetime] = None,
    ) -> AnomalyResult:
        if timestamp is None:
            timestamp = datetime.now()

        features = {
            "cpu_usage": cpu_usage,
            "memory_usage": memory_usage,
            "request_count": request_count,
        }

        anomaly_score = self.model.score_one(features)

        self.model.learn_one(features)

        is_anomaly = anomaly_score >= self.anomaly_threshold

        return AnomalyResult(
            id=self._next_id(),
            timestamp=timestamp,
            cpu_usage=cpu_usage,
            memory_usage=memory_usage,
            request_count=request_count,
            anomaly_score=anomaly_score,
            is_anomaly=is_anomaly,
        )

    def set_threshold(self, threshold: float) -> None:
        if 0.0 <= threshold <= 1.0:
            self.anomaly_threshold = threshold
        else:
            raise ValueError("Threshold must be between 0.0 and 1.0")
