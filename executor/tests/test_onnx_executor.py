import sys
import os
from unittest.mock import MagicMock

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hardware_metrics import HardwareMetricsCollector
from onnx_executor import ONNXExecutor, BatchResult

# ANTI-VIBE GATE — ONNXExecutor
# 1. INVARIANTS: HardwareMetrics populated in every BatchResult (PRD invariant 6).
# 2. CRASH SAFETY: Exception in session.run() propagates as Python exception;
#    gRPC server catches and returns gRPC error to gateway.
# 3. CONTENTION: Each call uses the registry.get() snapshot; registry is read-only
#    during inference. Concurrent calls safe because numpy arrays are not shared.
# 4. ADVERSARIAL:
#    (a) Empty batch (texts=[]) -> returns BatchResult with empty lists + hw_metrics
#    (b) session=None -> returns zero logits, hw_metrics still populated
#    (c) session.run() raises -> exception propagates, no silent swallowing
# 5. OBSERVABILITY: inference_latency_ms per batch visible in gRPC response.


def make_executor(mock_session=None):
    registry = MagicMock()
    registry.get.return_value = mock_session
    collector = HardwareMetricsCollector({"peak_flops_gflops": 14000, "peak_bw_gbps": 900})
    return ONNXExecutor(registry=registry, hw_collector=collector)


def make_mock_session(batch_logits=None):
    sess = MagicMock()
    if batch_logits is None:
        batch_logits = np.array([[0.7, 0.3]])
    sess.run.return_value = [batch_logits]
    sess.get_inputs.return_value = [
        MagicMock(name="input_ids"),
        MagicMock(name="attention_mask"),
    ]
    # Make input names accessible via .name attribute
    for inp in sess.get_inputs.return_value:
        pass
    return sess


def test_hw_metrics_always_populated():
    sess = make_mock_session(np.array([[0.7, 0.3]]))
    # Fix .name attribute on mock inputs
    inp1, inp2 = MagicMock(), MagicMock()
    inp1.name = "input_ids"
    inp2.name = "attention_mask"
    sess.get_inputs.return_value = [inp1, inp2]

    executor = make_executor(sess)
    result = executor.run_batch(["hello world"], variant="fp32")
    assert isinstance(result, BatchResult)
    assert result.hw_metrics is not None
    assert result.hw_metrics.roofline_region in ("compute_bound", "memory_bound")


def test_empty_batch_returns_hw_metrics():
    executor = make_executor(mock_session=None)
    result = executor.run_batch([], variant="fp32")
    assert result.hw_metrics is not None
    assert result.logits == []
    assert result.predicted_classes == []


def test_none_session_returns_zero_logits():
    executor = make_executor(mock_session=None)
    result = executor.run_batch(["text1", "text2"], variant="fp32")
    assert len(result.logits) == 2
    assert result.hw_metrics is not None


def test_predicted_class_valid():
    sess = make_mock_session(np.array([[2.0, -1.0]]))  # negative wins
    inp1, inp2 = MagicMock(), MagicMock()
    inp1.name = "input_ids"
    inp2.name = "attention_mask"
    sess.get_inputs.return_value = [inp1, inp2]

    executor = make_executor(sess)
    result = executor.run_batch(["test text"], variant="fp32")
    assert result.predicted_classes[0] in ("negative", "positive")
    assert 0.0 <= result.confidences[0] <= 1.0


def test_inference_latency_ms_positive():
    executor = make_executor(mock_session=None)
    result = executor.run_batch(["hello"], variant="fp32")
    assert result.inference_latency_ms >= 0
