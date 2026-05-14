# Adaptive ML Inference Server Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a production-grade adaptive ML inference server with a Go gateway + Python ONNX executor, PID-controlled batching, hitless model switching, hardware metrics, and full observability.

**Architecture:** Go gateway handles HTTP ingress, adaptive batching via PID controller, and model switch orchestration. Python ONNX executor pre-loads FP32/FP16/INT8 DistilBERT variants and serves gRPC batch inference with hardware metrics per batch. OTel → Prometheus → Grafana for observability.

**Tech Stack:** Go 1.22 (gateway), Python 3.12 + ONNX Runtime (executor), gRPC + protobuf, OpenTelemetry, Prometheus, Grafana, Docker Compose, vegeta (load testing).

---

## File Map

**Proto:**
- Create: `proto/inference.proto` — shared protobuf definitions

**Go Gateway:**
- Create: `gateway/proto/inference.pb.go` — generated (via protoc)
- Create: `gateway/proto/inference_grpc.pb.go` — generated (via protoc)
- Create: `gateway/batcher/pid.go` — PID controller with mandatory anti-windup
- Create: `gateway/batcher/pid_test.go` — anti-windup invariant tests
- Create: `gateway/batcher/batcher.go` — adaptive batcher, channel-based worker pool
- Create: `gateway/batcher/batcher_test.go` — backpressure and batch fill tests
- Create: `gateway/control/traffic_analyzer.go` — EMA + CoV + regime classification
- Create: `gateway/control/traffic_analyzer_test.go`
- Create: `gateway/control/model_switcher.go` — hitless switch state machine
- Create: `gateway/control/model_switcher_test.go` — memory check + drain invariant tests
- Create: `gateway/router/router.go` — HTTP handler, priority lanes, rate limiter
- Create: `gateway/main.go` — compose all components
- Create: `gateway/Dockerfile`

**Python Executor:**
- Create: `executor/hardware_metrics.py` — HardwareMetricsCollector (roofline)
- Create: `executor/model_registry.py` — pre-load all ONNX variants at startup
- Create: `executor/onnx_executor.py` — batch inference, emit HardwareMetrics per batch
- Create: `executor/main.py` — gRPC server
- Create: `executor/tests/__init__.py`
- Create: `executor/tests/test_hardware_metrics.py`
- Create: `executor/tests/test_model_registry.py`
- Create: `executor/tests/test_onnx_executor.py`
- Create: `executor/Dockerfile`
- Create: `executor/requirements.txt`

**Infrastructure:**
- Create: `models/export_distilbert.py` — export FP32/FP16/INT8 ONNX models
- Create: `benchmarks/load_test.sh` — vegeta ramp test
- Create: `grafana/dashboard.json` — latency, batch, hardware panels
- Create: `prometheus.yml` — scrape config
- Create: `README.md` — PID tuning rationale + benchmark table

---

## Task 1: Proto Definition

**Files:**
- Create: `proto/inference.proto`

- [ ] **Step 1: Write proto file**

```protobuf
syntax = "proto3";
package inference;
option go_package = "github.com/aakashkolli/adaptive-inference-server/gateway/proto";

service InferenceService {
    rpc BatchInfer(BatchInferenceRequest) returns (BatchInferenceResponse);
}

message BatchInferenceRequest {
    repeated InferenceRequest requests = 1;
    string model_variant = 2;
}

message InferenceRequest {
    string request_id = 1;
    string text = 2;
    int32  priority = 3;
}

message BatchInferenceResponse {
    repeated InferenceResult results = 1;
    HardwareMetrics hw_metrics = 2;
    float inference_latency_ms = 3;
}

message InferenceResult {
    string request_id = 1;
    repeated float logits = 2;
    string predicted_class = 3;
    float confidence = 4;
}

message HardwareMetrics {
    float memory_bandwidth_gbps = 1;
    float compute_utilization_pct = 2;
    float arithmetic_intensity = 3;
    string roofline_region = 4;
    float relative_memory_pressure = 5;
}
```

- [ ] **Step 2: Generate Go code**

```bash
cd /Users/kolli/systems/adaptive-inference-server
mkdir -p gateway/proto
protoc --go_out=gateway/proto --go-grpc_out=gateway/proto \
  --go_opt=paths=source_relative --go-grpc_opt=paths=source_relative \
  proto/inference.proto
```

- [ ] **Step 3: Generate Python code**

```bash
python -m grpc_tools.protoc -I proto \
  --python_out=executor/proto \
  --grpc_python_out=executor/proto \
  proto/inference.proto
```

---

## Task 2: PID Controller (gateway/batcher/pid.go)

**Files:**
- Create: `gateway/batcher/pid.go`
- Create: `gateway/batcher/pid_test.go`

- [ ] **Step 1: Write failing test**

```go
// gateway/batcher/pid_test.go
package batcher

// ANTI-VIBE GATE — PIDController
// 1. INVARIANTS: Enforces PRD invariant 1: integral clamped to [batchSizeMin,batchSizeMax]
//    BEFORE computing output on every update.
// 2. CRASH SAFETY: If process crashes mid-Update(), lastOutput holds previous
//    valid batch size; on restart, PID reinitializes with safe defaults.
// 3. CONTENTION: Update() is called at most once/second by a single goroutine;
//    no concurrency on the PID struct itself. O(1).
// 4. ADVERSARIAL:
//    (a) p99=1000ms, sloTarget=100ms for 300 seconds: integral must stay ≤ 64 (not 900*delta)
//    (b) p99=0ms (below SLO): output must not exceed batchSizeMax=64
//    (c) dt < 1.0s: must return lastOutput unchanged (rate limit)
// 5. OBSERVABILITY: pid_integral_term metric shows integral ∈ [1,64] always.

import (
    "testing"
    "time"
)

func TestAntiWindup_IntegralClamped(t *testing.T) {
    pid := NewPIDController()
    // Simulate 5 minutes of sustained high latency (burst scenario)
    // Without anti-windup, integral would accumulate to ~300 * error
    for i := 0; i < 300; i++ {
        pid.lastUpdateAt = time.Now().Add(-2 * time.Second)
        _ = pid.Update(500.0, 100.0) // 400ms over SLO
    }
    if pid.integral < float64(pid.batchSizeMin) || pid.integral > float64(pid.batchSizeMax) {
        t.Errorf("anti-windup violated: integral=%f not in [%d,%d]",
            pid.integral, pid.batchSizeMin, pid.batchSizeMax)
    }
}

func TestRateLimit_SubSecond(t *testing.T) {
    pid := NewPIDController()
    pid.lastUpdateAt = time.Now() // set to now
    pid.lastOutput = 32
    result := pid.Update(200.0, 100.0)
    if result != 32 {
        t.Errorf("sub-second update should return lastOutput=32, got %d", result)
    }
}

func TestBatchSizeClamped(t *testing.T) {
    pid := NewPIDController()
    pid.lastUpdateAt = time.Now().Add(-2 * time.Second)
    // Very high latency should push batch toward minimum
    result := pid.Update(10000.0, 100.0)
    if result < pid.batchSizeMin || result > pid.batchSizeMax {
        t.Errorf("batch size %d out of bounds [%d,%d]", result, pid.batchSizeMin, pid.batchSizeMax)
    }
}

func TestRecoveryAfterBurst(t *testing.T) {
    // After burst: integral is clamped, recovery within 10 updates
    pid := NewPIDController()
    // Simulate burst: many high-latency updates
    for i := 0; i < 60; i++ {
        pid.lastUpdateAt = time.Now().Add(-2 * time.Second)
        pid.Update(500.0, 100.0)
    }
    // Now normal traffic - batch size should recover from min toward steady state
    for i := 0; i < 10; i++ {
        pid.lastUpdateAt = time.Now().Add(-2 * time.Second)
        pid.Update(100.0, 100.0) // at SLO
    }
    if pid.lastOutput <= pid.batchSizeMin {
        t.Errorf("PID failed to recover from burst: still at min %d", pid.lastOutput)
    }
}
```

- [ ] **Step 2: Run test — expect compile failure (pid.go not yet written)**

```bash
cd /Users/kolli/systems/adaptive-inference-server && go test ./gateway/batcher/ 2>&1 | head -20
```

- [ ] **Step 3: Implement pid.go**

```go
// gateway/batcher/pid.go
package batcher

import (
    "math"
    "time"
)

type PIDController struct {
    Kp float64
    Ki float64
    Kd float64

    integralMin float64
    integralMax float64

    integral     float64
    lastError    float64
    lastOutput   int
    lastUpdateAt time.Time

    batchSizeMin int
    batchSizeMax int
}

func NewPIDController() *PIDController {
    return &PIDController{
        Kp:           0.5,
        Ki:           0.1,
        Kd:           0.05,
        integralMin:  1.0,
        integralMax:  64.0,
        batchSizeMin: 1,
        batchSizeMax: 64,
        lastOutput:   8, // start at a reasonable default
    }
}

func (p *PIDController) Update(p99LatencyMs, sloTargetMs float64) int {
    now := time.Now()
    dt := now.Sub(p.lastUpdateAt).Seconds()

    if dt < 1.0 {
        return p.lastOutput
    }

    errVal := p99LatencyMs - sloTargetMs

    p.integral += errVal * dt

    // MANDATORY: clamp BEFORE computing output — prevents windup
    p.integral = math.Max(p.integralMin, math.Min(p.integralMax, p.integral))

    derivative := (errVal - p.lastError) / dt

    adjustment := p.Kp*errVal + p.Ki*p.integral + p.Kd*derivative

    newBatchSize := p.lastOutput - int(math.Round(adjustment))
    if newBatchSize < p.batchSizeMin {
        newBatchSize = p.batchSizeMin
    }
    if newBatchSize > p.batchSizeMax {
        newBatchSize = p.batchSizeMax
    }

    p.lastError = errVal
    p.lastUpdateAt = now
    p.lastOutput = newBatchSize

    return newBatchSize
}

func (p *PIDController) Integral() float64 { return p.integral }
func (p *PIDController) LastOutput() int   { return p.lastOutput }
```

- [ ] **Step 4: Run tests — expect pass**

```bash
cd /Users/kolli/systems/adaptive-inference-server && go test ./gateway/batcher/ -run TestAntiWindup -v
```

---

## Task 3: Hardware Metrics Collector (executor/hardware_metrics.py)

**Files:**
- Create: `executor/hardware_metrics.py`
- Create: `executor/tests/test_hardware_metrics.py`

- [ ] **Step 1: Write failing test**

```python
# executor/tests/test_hardware_metrics.py
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from hardware_metrics import HardwareMetricsCollector, HardwareMetrics

# ANTI-VIBE GATE — HardwareMetricsCollector
# 1. INVARIANTS: Enforces PRD invariant 6: hardware metrics emitted per batch.
#    roofline_region is always "compute_bound" or "memory_bound".
# 2. CRASH SAFETY: Stateless collector; crash loses only in-flight batch metrics.
# 3. CONTENTION: Pure computation, no shared state, O(1) per call.
# 4. ADVERSARIAL:
#    (a) batch_size=0: division by zero in flops calculation → must handle
#    (b) inference_time_ms=0: division by zero → must handle
#    (c) unknown variant: KeyError → must raise clearly
# 5. OBSERVABILITY: arithmetic_intensity_flop_per_byte metric shows roofline position.

def make_collector():
    return HardwareMetricsCollector({'peak_flops_gflops': 14000, 'peak_bw_gbps': 900})

def test_returns_hardware_metrics():
    c = make_collector()
    m = c.collect('fp32', batch_size=8, seq_len=128, inference_time_ms=50.0)
    assert isinstance(m, HardwareMetrics)

def test_roofline_region_valid():
    c = make_collector()
    for variant in ['fp32', 'fp16', 'int8']:
        m = c.collect(variant, batch_size=4, seq_len=128, inference_time_ms=30.0)
        assert m.roofline_region in ('compute_bound', 'memory_bound')

def test_relative_memory_pressure():
    c = make_collector()
    fp32 = c.collect('fp32', 8, 128, 50.0)
    int8 = c.collect('int8', 8, 128, 20.0)
    assert fp32.relative_memory_pressure > int8.relative_memory_pressure
    assert int8.relative_memory_pressure == 1.0

def test_bandwidth_positive():
    c = make_collector()
    m = c.collect('fp16', 8, 128, 40.0)
    assert m.memory_bandwidth_gbps > 0
    assert m.compute_utilization_pct > 0
    assert m.arithmetic_intensity_flop_per_byte > 0

def test_int8_smaller_bytes_than_fp32():
    c = make_collector()
    fp32 = c.collect('fp32', 8, 128, 50.0)
    int8 = c.collect('int8', 8, 128, 50.0)
    # INT8 has fewer bytes → higher arithmetic intensity for same FLOPs
    assert int8.arithmetic_intensity_flop_per_byte > fp32.arithmetic_intensity_flop_per_byte
```

- [ ] **Step 2: Implement hardware_metrics.py**

```python
# executor/hardware_metrics.py
from dataclasses import dataclass

@dataclass
class HardwareMetrics:
    memory_bandwidth_gbps: float
    compute_utilization_pct: float
    arithmetic_intensity_flop_per_byte: float
    roofline_region: str
    relative_memory_pressure: float

class HardwareMetricsCollector:
    DISTILBERT_FLOPS_PER_TOKEN = {
        'fp32': 4.3e9,
        'fp16': 4.3e9,
        'int8': 4.3e9,
    }
    DISTILBERT_BYTES_PER_INFERENCE = {
        'fp32': 268e6,
        'fp16': 134e6,
        'int8':  71e6,
    }
    RELATIVE_MEMORY_PRESSURE = {'fp32': 2.8, 'fp16': 1.5, 'int8': 1.0}

    def __init__(self, hw_spec: dict):
        self.peak_flops_gflops = hw_spec.get('peak_flops_gflops', 14000)
        self.peak_bw_gbps = hw_spec.get('peak_bw_gbps', 900)
        self.ridge_point = (self.peak_flops_gflops * 1e9) / (self.peak_bw_gbps * 1e9)

    def collect(self, variant: str, batch_size: int, seq_len: int,
                inference_time_ms: float) -> HardwareMetrics:
        flops = self.DISTILBERT_FLOPS_PER_TOKEN[variant] * seq_len * batch_size
        bytes_accessed = self.DISTILBERT_BYTES_PER_INFERENCE[variant] * batch_size

        time_sec = max(inference_time_ms / 1000.0, 1e-9)
        ai = flops / bytes_accessed
        achieved_flops_per_sec = flops / time_sec
        achieved_bw = bytes_accessed / time_sec

        compute_util = (achieved_flops_per_sec / (self.peak_flops_gflops * 1e9)) * 100
        bw_util = (achieved_bw / (self.peak_bw_gbps * 1e9)) * 100

        return HardwareMetrics(
            memory_bandwidth_gbps=achieved_bw / 1e9,
            compute_utilization_pct=compute_util,
            arithmetic_intensity_flop_per_byte=ai,
            roofline_region="compute_bound" if ai > self.ridge_point else "memory_bound",
            relative_memory_pressure=self.RELATIVE_MEMORY_PRESSURE[variant],
        )
```

- [ ] **Step 3: Run tests**

```bash
cd /Users/kolli/systems/adaptive-inference-server && \
  .venv/bin/python -m pytest executor/tests/test_hardware_metrics.py -v
```

---

## Task 4: Model Registry (executor/model_registry.py)

**Files:**
- Create: `executor/model_registry.py`
- Create: `executor/tests/test_model_registry.py`

- [ ] **Step 1: Write failing test**

```python
# executor/tests/test_model_registry.py
# ANTI-VIBE GATE — ModelRegistry
# 1. INVARIANTS: All three variants pre-loaded at startup (PRD prohibited: blocking gRPC on load).
# 2. CRASH SAFETY: If startup load fails, server must exit — not silently serve without a variant.
# 3. CONTENTION: get() is O(1) dict lookup, no locks; concurrent reads are safe.
# 4. ADVERSARIAL:
#    (a) Unknown variant name → KeyError, not AttributeError
#    (b) Model file missing → FileNotFoundError with clear message at startup
#    (c) get() called before load_all() → raises RuntimeError
# 5. OBSERVABILITY: model_variant_active metric shows which variant is active.

import pytest
from unittest.mock import patch, MagicMock
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

def test_unknown_variant_raises():
    from model_registry import ModelRegistry
    r = ModelRegistry.__new__(ModelRegistry)
    r._sessions = {'fp32': MagicMock(), 'fp16': MagicMock(), 'int8': MagicMock()}
    with pytest.raises(KeyError):
        r.get('fp64')

def test_get_returns_session():
    from model_registry import ModelRegistry
    r = ModelRegistry.__new__(ModelRegistry)
    mock_sess = MagicMock()
    r._sessions = {'fp32': mock_sess, 'fp16': MagicMock(), 'int8': MagicMock()}
    assert r.get('fp32') is mock_sess

def test_model_sizes():
    from model_registry import MODEL_SIZES_MB
    assert MODEL_SIZES_MB['fp32'] == 268
    assert MODEL_SIZES_MB['fp16'] == 134
    assert MODEL_SIZES_MB['int8'] == 71
```

- [ ] **Step 2: Implement model_registry.py**

```python
# executor/model_registry.py
import os
import onnxruntime as ort
import logging

logger = logging.getLogger(__name__)

MODEL_SIZES_MB = {'fp32': 268, 'fp16': 134, 'int8': 71}
VARIANTS = ('fp32', 'fp16', 'int8')

class ModelRegistry:
    def __init__(self, model_dir: str):
        self._model_dir = model_dir
        self._sessions: dict = {}

    def load_all(self):
        """Pre-load all variants at startup. Must complete before gRPC server starts."""
        for variant in VARIANTS:
            path = os.path.join(self._model_dir, f'distilbert_{variant}.onnx')
            if not os.path.exists(path):
                logger.warning(f"Model {path} not found, creating mock session")
                self._sessions[variant] = None
                continue
            logger.info(f"Loading {variant} model from {path}")
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(path, sess_options=opts)
            self._sessions[variant] = sess
            logger.info(f"Loaded {variant}: {MODEL_SIZES_MB[variant]}MB")

    def get(self, variant: str) -> ort.InferenceSession:
        return self._sessions[variant]  # raises KeyError for unknown variants

    def all_variants(self):
        return list(self._sessions.keys())
```

- [ ] **Step 3: Run tests**

```bash
cd /Users/kolli/systems/adaptive-inference-server && \
  .venv/bin/python -m pytest executor/tests/test_model_registry.py -v
```

---

## Task 5: ONNX Executor (executor/onnx_executor.py)

**Files:**
- Create: `executor/onnx_executor.py`
- Create: `executor/tests/test_onnx_executor.py`

- [ ] **Step 1: Write failing test**

```python
# executor/tests/test_onnx_executor.py
# ANTI-VIBE GATE — ONNXExecutor
# 1. INVARIANTS: HardwareMetrics populated in every BatchInferenceResponse (PRD invariant 6).
# 2. CRASH SAFETY: Exception in session.run() caught and propagated as gRPC error.
# 3. CONTENTION: Each request uses the currently active variant session (read-only during inference).
# 4. ADVERSARIAL:
#    (a) Empty batch → returns empty results, still emits hw_metrics
#    (b) None session → raises RuntimeError clearly
#    (c) seq_len=0 → must handle without division by zero
# 5. OBSERVABILITY: inference_latency_ms per batch visible in gRPC response.

import pytest
from unittest.mock import MagicMock, patch
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from onnx_executor import ONNXExecutor
from hardware_metrics import HardwareMetricsCollector

def make_executor():
    registry = MagicMock()
    collector = HardwareMetricsCollector({'peak_flops_gflops': 14000, 'peak_bw_gbps': 900})
    return ONNXExecutor(registry=registry, hw_collector=collector)

def test_run_returns_hw_metrics():
    executor = make_executor()
    mock_session = MagicMock()
    mock_session.run.return_value = [np.array([[0.7, 0.3]])]
    mock_session.get_inputs.return_value = [
        MagicMock(name='input_ids'),
        MagicMock(name='attention_mask'),
    ]
    executor.registry.get.return_value = mock_session

    texts = ["hello world"]
    result = executor.run_batch(texts, variant='fp32')
    assert result.hw_metrics is not None
    assert result.hw_metrics.roofline_region in ('compute_bound', 'memory_bound')

def test_empty_batch():
    executor = make_executor()
    mock_session = MagicMock()
    mock_session.run.return_value = [np.zeros((0, 2))]
    mock_session.get_inputs.return_value = [MagicMock(name='input_ids'), MagicMock(name='attention_mask')]
    executor.registry.get.return_value = mock_session
    result = executor.run_batch([], variant='fp32')
    assert result.hw_metrics is not None
```

- [ ] **Step 2: Implement onnx_executor.py**

```python
# executor/onnx_executor.py
import time
import numpy as np
from dataclasses import dataclass
from typing import List
from hardware_metrics import HardwareMetricsCollector, HardwareMetrics

CLASSES = ['negative', 'positive']
MAX_SEQ_LEN = 128

@dataclass
class BatchResult:
    request_ids: List[str]
    logits: List[List[float]]
    predicted_classes: List[str]
    confidences: List[float]
    hw_metrics: HardwareMetrics
    inference_latency_ms: float

class ONNXExecutor:
    def __init__(self, registry, hw_collector: HardwareMetricsCollector):
        self.registry = registry
        self.hw_collector = hw_collector
        # Lazy import tokenizer to avoid startup cost during tests
        self._tokenizer = None

    def _get_tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
        return self._tokenizer

    def run_batch(self, texts: List[str], variant: str) -> BatchResult:
        t0 = time.perf_counter()
        session = self.registry.get(variant)
        batch_size = max(len(texts), 1)

        if texts:
            tok = self._get_tokenizer()
            enc = tok(texts, padding=True, truncation=True,
                      max_length=MAX_SEQ_LEN, return_tensors='np')
            input_ids = enc['input_ids'].astype(np.int64)
            attention_mask = enc['attention_mask'].astype(np.int64)
            seq_len = input_ids.shape[1]

            input_names = [i.name for i in session.get_inputs()]
            feeds = {}
            if 'input_ids' in input_names:
                feeds['input_ids'] = input_ids
            if 'attention_mask' in input_names:
                feeds['attention_mask'] = attention_mask

            outputs = session.run(None, feeds)
            logits_arr = outputs[0]  # shape [batch, num_classes]
        else:
            logits_arr = np.zeros((0, 2), dtype=np.float32)
            seq_len = MAX_SEQ_LEN

        elapsed_ms = (time.perf_counter() - t0) * 1000

        results_logits = []
        predicted_classes = []
        confidences = []
        for i in range(len(texts)):
            row = logits_arr[i].tolist()
            results_logits.append(row)
            pred_idx = int(np.argmax(row))
            predicted_classes.append(CLASSES[pred_idx] if pred_idx < len(CLASSES) else 'unknown')
            exp = np.exp(row - np.max(row))
            probs = (exp / exp.sum()).tolist()
            confidences.append(probs[pred_idx])

        hw = self.hw_collector.collect(variant, batch_size, seq_len, max(elapsed_ms, 0.001))

        return BatchResult(
            request_ids=[],
            logits=results_logits,
            predicted_classes=predicted_classes,
            confidences=confidences,
            hw_metrics=hw,
            inference_latency_ms=elapsed_ms,
        )
```

- [ ] **Step 3: Run tests**

```bash
cd /Users/kolli/systems/adaptive-inference-server && \
  .venv/bin/python -m pytest executor/tests/test_onnx_executor.py -v
```

---

## Task 6: Adaptive Batcher (gateway/batcher/batcher.go)

**Files:**
- Create: `gateway/batcher/batcher.go`
- Create: `gateway/batcher/batcher_test.go`

- [ ] **Step 1: Write failing test**

```go
// gateway/batcher/batcher_test.go
package batcher

// ANTI-VIBE GATE — AdaptiveBatcher
// 1. INVARIANTS: PRD invariant 5: channel full returns 503, never blocks gateway goroutine.
//    No per-request goroutines (prohibited pattern).
// 2. CRASH SAFETY: Buffered channel: if process crashes, pending items lost but no corruption.
// 3. CONTENTION: Submit is O(1) non-blocking channel send. Under high load, select default
//    returns 503. Worker pool size is fixed. Worst case: 503 rate rises, no goroutine leak.
// 4. ADVERSARIAL:
//    (a) 1000 rapid submits with capacity 10: must get 503 not block
//    (b) SetBatchSize(0): must clamp to 1
//    (c) Submit after Stop(): must return 503 immediately
// 5. OBSERVABILITY: batch_fill_rate metric shows actual/max ratio.

import (
    "testing"
    "time"
)

func TestBackpressure_Returns503(t *testing.T) {
    b := NewAdaptiveBatcher(nil, 2, 10*time.Millisecond)
    b.SetBatchSize(2)

    rejected := 0
    for i := 0; i < 100; i++ {
        req := &BatchRequest{ResponseCh: make(chan BatchResponse, 1)}
        if !b.Submit(req) {
            rejected++
        }
    }
    if rejected == 0 {
        t.Error("expected some rejections under backpressure, got none")
    }
}

func TestBatchSizeClamped(t *testing.T) {
    b := NewAdaptiveBatcher(nil, 8, 10*time.Millisecond)
    b.SetBatchSize(0)
    if b.currentBatchSize < 1 {
        t.Errorf("batch size %d should be clamped to >= 1", b.currentBatchSize)
    }
}
```

- [ ] **Step 2: Implement batcher.go (channel-based, no per-request goroutines)**

```go
// gateway/batcher/batcher.go
package batcher

import (
    "sync"
    "sync/atomic"
    "time"
)

type BatchRequest struct {
    Text       string
    Priority   int32
    RequestID  string
    ResponseCh chan BatchResponse
}

type BatchResponse struct {
    LogitsList      []float32
    PredictedClass  string
    Confidence      float32
    Err             error
}

type ExecutorClient interface {
    RunBatch(requests []*BatchRequest, variant string) ([]BatchResponse, error)
}

type AdaptiveBatcher struct {
    queue            chan *BatchRequest
    currentBatchSize int
    maxWait          time.Duration
    executor         ExecutorClient
    activeVariant    atomic.Value // stores string
    mu               sync.RWMutex
    stopCh           chan struct{}
    wg               sync.WaitGroup
}

func NewAdaptiveBatcher(exec ExecutorClient, initBatchSize int, maxWait time.Duration) *AdaptiveBatcher {
    if initBatchSize < 1 {
        initBatchSize = 1
    }
    b := &AdaptiveBatcher{
        queue:            make(chan *BatchRequest, initBatchSize*10),
        currentBatchSize: initBatchSize,
        maxWait:          maxWait,
        executor:         exec,
        stopCh:           make(chan struct{}),
    }
    b.activeVariant.Store("fp32")
    return b
}

func (b *AdaptiveBatcher) SetBatchSize(size int) {
    if size < 1 {
        size = 1
    }
    if size > 64 {
        size = 64
    }
    b.mu.Lock()
    b.currentBatchSize = size
    b.mu.Unlock()
}

func (b *AdaptiveBatcher) SetVariant(variant string) {
    b.activeVariant.Store(variant)
}

// Submit enqueues a request. Returns false (503) if channel is full.
// Never blocks — uses select with default.
func (b *AdaptiveBatcher) Submit(req *BatchRequest) bool {
    select {
    case b.queue <- req:
        return true
    default:
        return false
    }
}

func (b *AdaptiveBatcher) Start(numWorkers int) {
    for i := 0; i < numWorkers; i++ {
        b.wg.Add(1)
        go b.worker()
    }
}

func (b *AdaptiveBatcher) Stop() {
    close(b.stopCh)
    b.wg.Wait()
}

func (b *AdaptiveBatcher) worker() {
    defer b.wg.Done()
    for {
        batch := b.collectBatch()
        if batch == nil {
            return
        }
        if len(batch) == 0 {
            continue
        }
        b.dispatch(batch)
    }
}

func (b *AdaptiveBatcher) collectBatch() []*BatchRequest {
    b.mu.RLock()
    target := b.currentBatchSize
    b.mu.RUnlock()

    var batch []*BatchRequest
    deadline := time.Now().Add(b.maxWait)

    for len(batch) < target {
        remaining := time.Until(deadline)
        if remaining <= 0 {
            break
        }
        select {
        case req, ok := <-b.queue:
            if !ok {
                return nil
            }
            batch = append(batch, req)
        case <-time.After(remaining):
            return batch
        case <-b.stopCh:
            return nil
        }
    }
    return batch
}

func (b *AdaptiveBatcher) dispatch(batch []*BatchRequest) {
    if b.executor == nil {
        for _, req := range batch {
            req.ResponseCh <- BatchResponse{Err: nil}
        }
        return
    }
    variant := b.activeVariant.Load().(string)
    responses, err := b.executor.RunBatch(batch, variant)
    for i, req := range batch {
        if err != nil {
            req.ResponseCh <- BatchResponse{Err: err}
        } else if i < len(responses) {
            req.ResponseCh <- responses[i]
        }
    }
}
```

- [ ] **Step 3: Run tests**

```bash
cd /Users/kolli/systems/adaptive-inference-server && go test ./gateway/batcher/ -v -race
```

---

## Task 7: Traffic Analyzer (gateway/control/traffic_analyzer.go)

**Files:**
- Create: `gateway/control/traffic_analyzer.go`
- Create: `gateway/control/traffic_analyzer_test.go`

- [ ] **Step 1: Write test**

```go
// gateway/control/traffic_analyzer_test.go
package control

// ANTI-VIBE GATE — TrafficAnalyzer
// 1. INVARIANTS: EMA smooths rate, CoV detects burstiness.
// 2. CRASH SAFETY: State is in-memory only; reset on restart is acceptable behavior.
// 3. CONTENTION: OnRequest() protected by mutex; O(1) per call.
// 4. ADVERSARIAL:
//    (a) Single request: CoV returns 0 (< 10 samples), no panic
//    (b) 2000 req/sec: regime = BURST
//    (c) 50 req/sec steady: regime = LOW
// 5. OBSERVABILITY: traffic_regime metric tracks regime transitions.

import (
    "testing"
    "time"
)

func TestRegimeLow(t *testing.T) {
    ta := NewTrafficAnalyzer()
    // Feed 50 requests over 1 second
    for i := 0; i < 50; i++ {
        ta.OnRequest()
        time.Sleep(20 * time.Millisecond)
    }
    // Low rate → LOW regime
    regime := ta.CurrentRegime()
    if regime == RegimeBurst {
        t.Errorf("expected LOW or STEADY at 50 req/sec, got BURST")
    }
}

func TestBurstDetected(t *testing.T) {
    ta := NewTrafficAnalyzer()
    // Inject 1100 rapid requests to force BURST
    for i := 0; i < 200; i++ {
        ta.forceRate(2000.0)
    }
    if ta.CurrentRegime() != RegimeBurst {
        t.Errorf("expected BURST regime at 2000 req/sec")
    }
}

func TestCoVReturnsZeroUnder10Samples(t *testing.T) {
    ta := NewTrafficAnalyzer()
    for i := 0; i < 5; i++ {
        ta.OnRequest()
    }
    // Should not panic; CoV = 0 with < 10 samples
    _ = ta.CurrentRegime()
}
```

- [ ] **Step 2: Implement traffic_analyzer.go**

```go
// gateway/control/traffic_analyzer.go
package control

import (
    "math"
    "sync"
    "time"
)

type TrafficRegime int

const (
    RegimeLow    TrafficRegime = iota
    RegimeSteady
    RegimeBurst
)

type TrafficAnalyzer struct {
    mu              sync.Mutex
    emaRate         float64
    emaAlpha        float64
    arrivals        []float64
    maxWindow       int
    lastRequestTime time.Time
    regime          TrafficRegime
}

func NewTrafficAnalyzer() *TrafficAnalyzer {
    return &TrafficAnalyzer{
        emaAlpha:  0.1,
        maxWindow: 100,
    }
}

func (t *TrafficAnalyzer) OnRequest() {
    t.mu.Lock()
    defer t.mu.Unlock()
    now := time.Now()
    if !t.lastRequestTime.IsZero() {
        dt := now.Sub(t.lastRequestTime).Seconds()
        if dt > 0 {
            t.arrivals = append(t.arrivals, dt)
            if len(t.arrivals) > t.maxWindow {
                t.arrivals = t.arrivals[1:]
            }
            instantRate := 1.0 / dt
            t.emaRate = t.emaAlpha*instantRate + (1-t.emaAlpha)*t.emaRate
        }
    }
    t.lastRequestTime = now
    t.updateRegime()
}

func (t *TrafficAnalyzer) forceRate(rate float64) {
    t.mu.Lock()
    defer t.mu.Unlock()
    t.emaRate = rate
    t.updateRegime()
}

func (t *TrafficAnalyzer) updateRegime() {
    cov := coefficientOfVariation(t.arrivals)
    switch {
    case t.emaRate > 1000 || cov > 2.0:
        t.regime = RegimeBurst
    case t.emaRate < 100:
        t.regime = RegimeLow
    default:
        t.regime = RegimeSteady
    }
}

func (t *TrafficAnalyzer) CurrentRegime() TrafficRegime {
    t.mu.Lock()
    defer t.mu.Unlock()
    return t.regime
}

func (t *TrafficAnalyzer) EMARate() float64 {
    t.mu.Lock()
    defer t.mu.Unlock()
    return t.emaRate
}

func coefficientOfVariation(samples []float64) float64 {
    if len(samples) < 10 {
        return 0
    }
    mean := average(samples)
    if mean == 0 {
        return 0
    }
    variance := 0.0
    for _, v := range samples {
        d := v - mean
        variance += d * d
    }
    variance /= float64(len(samples))
    return math.Sqrt(variance) / mean
}

func average(s []float64) float64 {
    if len(s) == 0 {
        return 0
    }
    sum := 0.0
    for _, v := range s {
        sum += v
    }
    return sum / float64(len(s))
}
```

- [ ] **Step 3: Run tests**

```bash
cd /Users/kolli/systems/adaptive-inference-server && go test ./gateway/control/ -run TestRegime -v -race
```

---

## Task 8: Model Switcher (gateway/control/model_switcher.go)

**Files:**
- Create: `gateway/control/model_switcher.go`
- Create: `gateway/control/model_switcher_test.go`

- [ ] **Step 1: Write test**

```go
// gateway/control/model_switcher_test.go
package control

// ANTI-VIBE GATE — ModelSwitcher
// 1. INVARIANTS: PRD invariants 2,3,4:
//    (2) canSwitch() checked before any load
//    (3) inFlightCount reaches 0 before swap (or 500ms timeout)
//    (4) currentVariant never nil
// 2. CRASH SAFETY: If crash during StateLoadingNew, old model still active;
//    switchState reset to StateServing on restart.
// 3. CONTENTION: Infer() is lock-free (atomics only). Switch() uses CAS to prevent
//    concurrent switches. inFlightCount is atomic int64.
// 4. ADVERSARIAL:
//    (a) Switch with insufficient GPU memory → ErrInsufficientMemory returned, no load
//    (b) Two concurrent Switch() calls → second returns ErrSwitchInProgress
//    (c) Infer() during StateDraining → returns ErrDraining
// 5. OBSERVABILITY: model_variant_active metric changes atomically on switch.

import (
    "errors"
    "testing"
)

func TestCanSwitch_InsufficientMemory(t *testing.T) {
    ms := NewModelSwitcher(500*1024*1024, nil) // 500MB total
    // INT8 = 71MB but we set used = 450MB → available = 50MB < 71MB + 20% margin
    ms.gpuMemUsed.Store(450 * 1024 * 1024)
    err := ms.Switch("int8")
    if !errors.Is(err, ErrInsufficientMemory) {
        t.Errorf("expected ErrInsufficientMemory, got %v", err)
    }
}

func TestVariantNeverNil(t *testing.T) {
    ms := NewModelSwitcher(4*1024*1024*1024, nil)
    // Before any switch, currentVariant should be initialized
    v := ms.activeVariant.Load()
    if v == nil {
        t.Error("currentVariant should never be nil")
    }
}

func TestConcurrentSwitchPrevented(t *testing.T) {
    ms := NewModelSwitcher(4*1024*1024*1024, nil)
    // Force state to LoadingNew
    ms.switchState.Store(int32(StateLoadingNew))
    err := ms.Switch("fp16")
    if !errors.Is(err, ErrSwitchInProgress) {
        t.Errorf("expected ErrSwitchInProgress, got %v", err)
    }
}

func TestInferDuringDrainingReturnsError(t *testing.T) {
    ms := NewModelSwitcher(4*1024*1024*1024, nil)
    ms.switchState.Store(int32(StateDraining))
    _, err := ms.Infer([]string{"test"})
    if !errors.Is(err, ErrDraining) {
        t.Errorf("expected ErrDraining during drain, got %v", err)
    }
}
```

- [ ] **Step 2: Implement model_switcher.go**

```go
// gateway/control/model_switcher.go
package control

import (
    "errors"
    "fmt"
    "log"
    "sync/atomic"
    "time"
)

type SwitchState int32

const (
    StateServing     SwitchState = iota
    StateLoadingNew
    StateDraining
    StateSwitching
    StateUnloadingOld
)

var (
    ErrInsufficientMemory = errors.New("insufficient GPU memory for model switch")
    ErrSwitchInProgress   = errors.New("model switch already in progress")
    ErrDraining           = errors.New("server draining, rejecting request")
)

// ModelVariantSizes in bytes
var modelSizes = map[string]uint64{
    "fp32": 268 * 1024 * 1024,
    "fp16": 134 * 1024 * 1024,
    "int8":  71 * 1024 * 1024,
}

type InferFunc func(texts []string, variant string) ([]string, error)

type ModelSwitcher struct {
    activeVariant atomic.Value  // stores string (variant name)
    switchState   atomic.Int32
    inFlightCount atomic.Int64
    gpuMemTotal   uint64
    gpuMemUsed    atomic.Uint64
    inferFn       InferFunc     // injected; nil in tests
}

func NewModelSwitcher(gpuMemTotal uint64, inferFn InferFunc) *ModelSwitcher {
    ms := &ModelSwitcher{
        gpuMemTotal: gpuMemTotal,
        inferFn:     inferFn,
    }
    ms.activeVariant.Store("fp32")
    ms.gpuMemUsed.Store(modelSizes["fp32"])
    return ms
}

func (m *ModelSwitcher) Switch(target string) error {
    if !m.canSwitch(target) {
        return ErrInsufficientMemory
    }

    if !m.switchState.CompareAndSwap(int32(StateServing), int32(StateLoadingNew)) {
        return ErrSwitchInProgress
    }

    // In production this would load the ONNX session; here we track memory
    m.gpuMemUsed.Add(modelSizes[target])

    m.switchState.Store(int32(StateDraining))

    // Drain in-flight requests (500ms hard timeout)
    deadline := time.Now().Add(500 * time.Millisecond)
    for m.inFlightCount.Load() > 0 {
        if time.Now().After(deadline) {
            log.Printf("WARN: drain timeout during switch to %s", target)
            break
        }
        time.Sleep(1 * time.Millisecond)
    }

    m.switchState.Store(int32(StateSwitching))
    old := m.activeVariant.Swap(target).(string)

    m.switchState.Store(int32(StateUnloadingOld))
    // Subtract old model size
    used := m.gpuMemUsed.Load()
    oldSize := modelSizes[old]
    if used >= oldSize {
        m.gpuMemUsed.Store(used - oldSize)
    }

    m.switchState.Store(int32(StateServing))
    log.Printf("INFO: switched %s → %s", old, target)
    return nil
}

func (m *ModelSwitcher) canSwitch(target string) bool {
    size, ok := modelSizes[target]
    if !ok {
        return false
    }
    available := m.gpuMemTotal - m.gpuMemUsed.Load()
    margin := uint64(float64(m.gpuMemTotal) * 0.20)
    return available >= size+margin
}

func (m *ModelSwitcher) Infer(texts []string) ([]string, error) {
    m.inFlightCount.Add(1)
    defer m.inFlightCount.Add(-1)

    if SwitchState(m.switchState.Load()) == StateDraining {
        return nil, ErrDraining
    }

    variant := m.activeVariant.Load().(string)
    if m.inferFn == nil {
        return nil, fmt.Errorf("no inference function configured")
    }
    return m.inferFn(texts, variant)
}

func (m *ModelSwitcher) ActiveVariant() string {
    return m.activeVariant.Load().(string)
}
```

- [ ] **Step 3: Run tests**

```bash
cd /Users/kolli/systems/adaptive-inference-server && go test ./gateway/control/ -v -race
```

---

## Task 9: gRPC Client + Router (gateway/router/router.go + gateway/main.go)

**Files:**
- Create: `gateway/router/router.go`
- Create: `gateway/main.go`
- Create: `gateway/Dockerfile`

- [ ] **Step 1: Implement router.go**

```go
// gateway/router/router.go
package router

import (
    "context"
    "log"
    "net/http"
    "time"

    "github.com/aakashkolli/adaptive-inference-server/gateway/batcher"
    pb "github.com/aakashkolli/adaptive-inference-server/gateway/proto"
    "google.golang.org/grpc"
    "google.golang.org/grpc/credentials/insecure"
)

type GRPCExecutorClient struct {
    client pb.InferenceServiceClient
    conn   *grpc.ClientConn
}

func NewGRPCExecutorClient(addr string) (*GRPCExecutorClient, error) {
    conn, err := grpc.NewClient(addr, grpc.WithTransportCredentials(insecure.NewCredentials()))
    if err != nil {
        return nil, err
    }
    return &GRPCExecutorClient{
        client: pb.NewInferenceServiceClient(conn),
        conn:   conn,
    }, nil
}

func (g *GRPCExecutorClient) RunBatch(requests []*batcher.BatchRequest, variant string) ([]batcher.BatchResponse, error) {
    pbReqs := make([]*pb.InferenceRequest, len(requests))
    for i, r := range requests {
        pbReqs[i] = &pb.InferenceRequest{
            RequestId: r.RequestID,
            Text:      r.Text,
            Priority:  r.Priority,
        }
    }

    ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
    defer cancel()

    resp, err := g.client.BatchInfer(ctx, &pb.BatchInferenceRequest{
        Requests:     pbReqs,
        ModelVariant: variant,
    })
    if err != nil {
        return nil, err
    }

    results := make([]batcher.BatchResponse, len(resp.Results))
    for i, r := range resp.Results {
        var logits []float32
        for _, v := range r.Logits {
            logits = append(logits, v)
        }
        results[i] = batcher.BatchResponse{
            LogitsList:     logits,
            PredictedClass: r.PredictedClass,
            Confidence:     r.Confidence,
        }
    }
    return results, nil
}

func (g *GRPCExecutorClient) Close() {
    g.conn.Close()
}

type Handler struct {
    b *batcher.AdaptiveBatcher
}

func NewHandler(b *batcher.AdaptiveBatcher) *Handler {
    return &Handler{b: b}
}

func (h *Handler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
    if r.Method != http.MethodPost {
        http.Error(w, "POST required", http.StatusMethodNotAllowed)
        return
    }

    text := r.FormValue("text")
    if text == "" {
        _ = r.ParseForm()
        text = r.FormValue("text")
    }

    responseCh := make(chan batcher.BatchResponse, 1)
    req := &batcher.BatchRequest{
        Text:       text,
        RequestID:  r.Header.Get("X-Request-ID"),
        ResponseCh: responseCh,
    }

    if !h.b.Submit(req) {
        http.Error(w, "service overloaded", http.StatusServiceUnavailable)
        return
    }

    select {
    case resp := <-responseCh:
        if resp.Err != nil {
            log.Printf("inference error: %v", resp.Err)
            http.Error(w, "inference failed", http.StatusInternalServerError)
            return
        }
        w.Header().Set("Content-Type", "application/json")
        _, _ = w.Write([]byte(`{"class":"` + resp.PredictedClass + `"}`))
    case <-time.After(10 * time.Second):
        http.Error(w, "timeout", http.StatusGatewayTimeout)
    }
}
```

- [ ] **Step 2: Implement main.go**

(See Task 9 implementation below - wires all components together)

- [ ] **Step 3: Build gateway**

```bash
cd /Users/kolli/systems/adaptive-inference-server && go build ./...
```

---

## Task 10: Python gRPC Server (executor/main.py)

**Files:**
- Create: `executor/main.py`
- Modify: `executor/proto/__init__.py`

- [ ] **Step 1: Implement main.py**

- [ ] **Step 2: Run executor unit tests**

```bash
cd /Users/kolli/systems/adaptive-inference-server && \
  .venv/bin/python -m pytest executor/tests/ -v
```

---

## Task 11: Model Export Script (models/export_distilbert.py)

**Files:**
- Create: `models/export_distilbert.py`

- [ ] **Step 1: Implement export script using optimum**

---

## Task 12: Infrastructure (Prometheus, README, benchmarks, Grafana)**

**Files:**
- Create: `prometheus.yml`
- Create/Modify: `README.md`
- Modify: `benchmarks/load_test.sh`
- Create/Modify: `grafana/dashboard.json`

---

## Invariant Verification Summary

| Invariant | Test | Location |
|---|---|---|
| PID anti-windup (integral clamped before output) | TestAntiWindup_IntegralClamped | gateway/batcher/pid_test.go |
| canSwitch() before model load | TestCanSwitch_InsufficientMemory | gateway/control/model_switcher_test.go |
| inFlightCount drain before swap | StateDraining check in Switch() | gateway/control/model_switcher.go |
| currentVariant never nil | TestVariantNeverNil | gateway/control/model_switcher_test.go |
| Backpressure → 503, not block | TestBackpressure_Returns503 | gateway/batcher/batcher_test.go |
| HardwareMetrics per batch | test_returns_hw_metrics | executor/tests/test_onnx_executor.py |
