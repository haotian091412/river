from __future__ import annotations

from collections import deque
from typing import Deque, Iterator, List, Optional

from anomaly_tool.detector import AnomalyResult


class DataBuffer:
    def __init__(self, max_size: int = 100):
        self.max_size = max_size
        self._buffer: Deque[AnomalyResult] = deque(maxlen=max_size)
        self._id_map: dict[int, AnomalyResult] = {}

    def add(self, result: AnomalyResult) -> None:
        if len(self._buffer) >= self.max_size:
            oldest = self._buffer[0]
            if oldest.id in self._id_map:
                del self._id_map[oldest.id]

        self._buffer.append(result)
        self._id_map[result.id] = result

    def get_all(self) -> List[AnomalyResult]:
        return list(self._buffer)

    def get_by_id(self, result_id: int) -> Optional[AnomalyResult]:
        return self._id_map.get(result_id)

    def get_anomalies(self) -> List[AnomalyResult]:
        return [r for r in self._buffer if r.is_anomaly]

    def get_latest(self, n: int = 1) -> List[AnomalyResult]:
        if n <= 0:
            return []
        return list(self._buffer)[-n:]

    def clear(self) -> None:
        self._buffer.clear()
        self._id_map.clear()

    def __len__(self) -> int:
        return len(self._buffer)

    def __iter__(self) -> Iterator[AnomalyResult]:
        return iter(self._buffer)

    def to_dict_list(self) -> List[dict]:
        return [
            {
                "id": r.id,
                "timestamp": r.timestamp.isoformat(),
                "cpu_usage": r.cpu_usage,
                "memory_usage": r.memory_usage,
                "request_count": r.request_count,
                "anomaly_score": round(r.anomaly_score, 2),
                "is_anomaly": r.is_anomaly,
            }
            for r in self._buffer
        ]
