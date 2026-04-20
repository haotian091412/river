from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional


@dataclass
class DataStreamConfig:
    cpu_base: float = 30.0
    cpu_variance: float = 10.0
    memory_base: float = 50.0
    memory_variance: float = 5.0
    request_base: float = 100.0
    request_variance: float = 30.0
    anomaly_probability: float = 0.05
    anomaly_cpu_multiplier: float = 3.0
    anomaly_memory_multiplier: float = 2.5
    anomaly_request_multiplier: float = 5.0


class DataGenerator:
    def __init__(self, seed: Optional[int] = None):
        self._rng = random.Random(seed)
        self._last_timestamp: Optional[datetime] = None

    def generate(self, config: Optional[DataStreamConfig] = None) -> dict:
        if config is None:
            config = DataStreamConfig()

        if self._last_timestamp is None:
            timestamp = datetime.now()
        else:
            timestamp = self._last_timestamp + timedelta(seconds=1)
        self._last_timestamp = timestamp

        is_anomaly = self._rng.random() < config.anomaly_probability

        if is_anomaly:
            cpu_usage = min(100.0, config.cpu_base * config.anomaly_cpu_multiplier + self._rng.uniform(-5, 5))
            memory_usage = min(100.0, config.memory_base * config.anomaly_memory_multiplier + self._rng.uniform(-5, 5))
            request_count = config.request_base * config.anomaly_request_multiplier + self._rng.uniform(-50, 50)
        else:
            cpu_usage = config.cpu_base + self._rng.uniform(-config.cpu_variance, config.cpu_variance)
            memory_usage = config.memory_base + self._rng.uniform(-config.memory_variance, config.memory_variance)
            request_count = config.request_base + self._rng.uniform(-config.request_variance, config.request_variance)

        cpu_usage = max(0.0, min(100.0, cpu_usage))
        memory_usage = max(0.0, min(100.0, memory_usage))
        request_count = max(0.0, request_count)

        return {
            "timestamp": timestamp,
            "cpu_usage": round(cpu_usage, 2),
            "memory_usage": round(memory_usage, 2),
            "request_count": round(request_count, 2),
            "is_injected_anomaly": is_anomaly,
        }

    def reset(self) -> None:
        self._last_timestamp = None
