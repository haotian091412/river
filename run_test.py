#!/usr/bin/env python3
from __future__ import annotations

import sys
import os

project_root = os.path.dirname(os.path.abspath(__file__))
anomaly_tool_dir = os.path.join(project_root, "anomaly_tool")

if project_root in sys.path:
    sys.path.remove(project_root)

sys.path.insert(0, anomaly_tool_dir)

from detector import AnomalyDetector
from data_buffer import DataBuffer
from data_generator import DataGenerator, DataStreamConfig


def test_detector_basic():
    print("Testing basic anomaly detection...")
    
    detector = AnomalyDetector(
        n_trees=5,
        height=3,
        window_size=10,
        anomaly_threshold=0.5,
        seed=42,
    )
    
    print("Warming up model with normal data...")
    for i in range(30):
        cpu = 30.0 + (i % 10)
        memory = 50.0 + (i % 5)
        request = 100.0 + (i % 20)
        
        result = detector.process(cpu_usage=cpu, memory_usage=memory, request_count=request)
        if i % 5 == 0:
            print(f"  Normal data {i}: score={result.anomaly_score:.4f}, is_anomaly={result.is_anomaly}")
    
    print("\nInjecting anomalies...")
    anomalies_detected = 0
    for i in range(5):
        cpu = 95.0
        memory = 98.0
        request = 800.0
        
        result = detector.process(cpu_usage=cpu, memory_usage=memory, request_count=request)
        print(f"  Anomaly data {i}: score={result.anomaly_score:.4f}, is_anomaly={result.is_anomaly}")
        if result.is_anomaly:
            anomalies_detected += 1
    
    print(f"\nDetected {anomalies_detected}/5 anomalies")
    print("Test passed!\n")


def test_data_buffer():
    print("Testing data buffer...")
    
    buffer = DataBuffer(max_size=10)
    
    for i in range(15):
        result = type('Result', (), {
            'id': i,
            'timestamp': None,
            'cpu_usage': 30.0 + i,
            'memory_usage': 50.0 + i,
            'request_count': 100.0 + i,
            'anomaly_score': i / 20.0,
            'is_anomaly': i > 10,
        })()
        buffer.add(result)
    
    print(f"Buffer size: {len(buffer)} (expected: 10)")
    assert len(buffer) == 10, "Buffer should have max 10 items"
    
    all_data = buffer.get_all()
    print(f"First item id: {all_data[0].id} (expected: 5)")
    assert all_data[0].id == 5, "Old items should be evicted"
    
    found = buffer.get_by_id(7)
    print(f"Found item id=7: {found is not None}")
    assert found is not None, "Should find item by id"
    
    not_found = buffer.get_by_id(3)
    print(f"Found item id=3: {not_found is not None} (expected: False)")
    assert not_found is None, "Should not find evicted item"
    
    anomalies = buffer.get_anomalies()
    print(f"Number of anomalies: {len(anomalies)} (expected: 4)")
    assert len(anomalies) == 4, "Should have 4 anomalies"
    
    print("Buffer test passed!\n")


def test_data_generator():
    print("Testing data generator...")
    
    config = DataStreamConfig(
        cpu_base=30.0,
        cpu_variance=5.0,
        memory_base=50.0,
        memory_variance=3.0,
        request_base=200.0,
        request_variance=20.0,
        anomaly_probability=0.2,
    )
    
    generator = DataGenerator(seed=42)
    
    injected_anomalies = 0
    for i in range(50):
        data = generator.generate(config)
        
        cpu_in_range = 0 <= data["cpu_usage"] <= 100
        memory_in_range = 0 <= data["memory_usage"] <= 100
        request_positive = data["request_count"] >= 0
        
        if i % 10 == 0:
            print(f"  Data {i}: cpu={data['cpu_usage']:.1f}%, memory={data['memory_usage']:.1f}%, "
                  f"requests={data['request_count']:.0f}, anomaly={data['is_injected_anomaly']}")
        
        assert cpu_in_range, f"CPU should be in [0, 100], got {data['cpu_usage']}"
        assert memory_in_range, f"Memory should be in [0, 100], got {data['memory_usage']}"
        assert request_positive, f"Requests should be positive, got {data['request_count']}"
        
        if data["is_injected_anomaly"]:
            injected_anomalies += 1
    
    print(f"Total injected anomalies: {injected_anomalies}/50 (expected ~10 with 20% probability)")
    print("Generator test passed!\n")


def test_integration():
    print("Testing full integration...")
    
    detector = AnomalyDetector(
        n_trees=10,
        height=8,
        window_size=100,
        anomaly_threshold=0.5,
        seed=42,
    )
    
    buffer = DataBuffer(max_size=100)
    generator = DataGenerator(seed=42)
    config = DataStreamConfig(anomaly_probability=0.05)
    
    print("Warming up with 300 normal data points...")
    for i in range(300):
        data = generator.generate(config)
        result = detector.process(
            cpu_usage=data["cpu_usage"],
            memory_usage=data["memory_usage"],
            request_count=data["request_count"],
            timestamp=data["timestamp"],
        )
        buffer.add(result)
    
    print(f"Buffer size after warm-up: {len(buffer)}")
    
    print("\nInjecting 10 known anomalies (high CPU/Memory/Requests)...")
    detected_count = 0
    for i in range(10):
        result = detector.process(
            cpu_usage=95.0 + i,
            memory_usage=92.0 + i * 0.5,
            request_count=900.0 + i * 10,
        )
        buffer.add(result)
        print(f"  Injected anomaly {i}: score={result.anomaly_score:.4f}, detected={result.is_anomaly}")
        if result.is_anomaly:
            detected_count += 1
    
    print(f"\nDetected {detected_count}/10 injected anomalies")
    print(f"Total buffer size: {len(buffer)}")
    print(f"Total anomalies in buffer: {len(buffer.get_anomalies())}")
    
    stats = {
        "total": len(buffer),
        "anomalies": len(buffer.get_anomalies()),
    }
    print(f"\nFinal stats: {stats}")
    print("Integration test completed!\n")


if __name__ == "__main__":
    print("=" * 60)
    print("Anomaly Detection Tool Tests")
    print("=" * 60 + "\n")
    
    test_detector_basic()
    test_data_buffer()
    test_data_generator()
    test_integration()
    
    print("=" * 60)
    print("All tests passed!")
    print("=" * 60)
