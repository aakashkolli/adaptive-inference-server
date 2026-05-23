# Adaptive ML Inference Server

A self-tuning inference server that continuously adjusts how it serves requests based on real traffic conditions. It dynamically changes batch size, model precision, and serving strategy to meet a configurable p99 latency SLO while keeping GPU utilization efficient.

It serves a DistilBERT text classification model across FP32, FP16, INT8 variants with hitless model switching and full observability.

## What It Does

Static batch sizes waste GPU capacity at low traffic and violate latency SLOs at high traffic. This system closes the feedback loop between traffic, latency, and compute efficiency. 

A PID controller adjusts batch size based on the observed p99 latency, updating decisions continuously as load changes. A traffic analyzer monitors request patterns using an exponential moving average of arrival rate combined with coefficient of variation to detect burstiness. These signals drive precision selection across 3 model variants (INT8 is used during low traffic to minimize cost, FP16 handles steady load, and FP32 is reserved for burst conditions where stability and accuracy matter more). Model transitions are hitless, so in-flight requests continue without interruption during swaps.

### Key Challenges & Solutions

**Stable control under bursty traffic (PID anti-windup)**

Burst traffic can cause the integral term to accumulate error, which keeps batch size stuck at its minimum even after load drops. To prevent this, the integral term is clamped within `[1, 64]` before computing the control output. This keeps the controller responsive and allows recovery within a few control cycles.

**Safe model switching under GPU constraints (memory accounting)**

Model swaps only proceed when GPU memory availability can support the incoming model plus a 20% safety margin. This prevents out-of-memory failures during transitions and ensures stable switching between precision variants.

**Zero-contention inference path (lock-free hot path)**

The inference path avoids locking entirely by storing the active model reference in `atomic.Value`. This keeps request handling fast and consistent under high concurrency.

**Backpressure instead of blocking (queue saturation handling)**

When the batching queue reaches capacity, the system returns a 503 response immediately. This avoids blocking gateway threads and preserves overall system responsiveness during overload conditions.

## Architecture

```mermaid
flowchart TD
    C[HTTP Client] -->|POST /infer| GW[(Go Gateway<br>:8080)]

    GW -->|priority=1| HP[High-Priority<br>Direct Dispatch]
    GW -->|priority=0| AB[Adaptive Batcher<br>batch_size: PID output<br>range: 1-64<br>max_wait: 10ms]

    AB -->|channel full| R503((503 Service Unavailable))

    HP -->|1-element batch| GRPC[[gRPC BatchInfer]]
    AB -->|N-element batch| GRPC

    GRPC -->|BatchInferenceRequest| EX[(Python ONNX Executor<br>:50051)]

    EX --> MR[(Model Registry<br>FP32 268MB / FP16 134MB / INT8 71MB<br>all pre-loaded at startup)]
    MR -->|session.run| ORT[(ONNX Runtime)]
    ORT -->|logits + hw_metrics| GW

    GW --> LT[(p99 Latency Tracker<br>sliding window 1000 samples)]
    LT -->|p99 every 1s| PID[(PID Controller<br>Kp=0.5 Ki=0.1 Kd=0.05<br>integral clamped to 1-64)]
    PID -->|new batch_size| AB

    GW --> TA[(Traffic Analyzer<br>EMA alpha=0.1 / CoV threshold=2.0)]
    TA -->|LOW / STEADY / BURST| MS[(Model Switcher<br>5-step state machine<br>memory check before load)]
    MS -->|int8 / fp16 / fp32| AB

    GW -->|10% of requests| SH[(Shadow Router<br>A/B async comparison)]

    GW -->|:9090| PROM[(Prometheus)]
    PROM --> GRAF[(Grafana<br>:3000)]
```

## Components

| Component        | Language / Stack           | Role                                                                                                         |
| ---------------- | -------------------------- | ------------------------------------------------------------------------------------------------------------ |
| Go Gateway       | Go 1.26                    | HTTP server, adaptive batching, PID control loop, traffic analysis, and model switching                      |
| Python Executor  | Python 3.12 + ONNX Runtime | gRPC inference service, hardware metrics collection, and multi-precision model registry                      |
| PID Controller   | Go                         | Dynamically adjusts batch size to maintain p99 latency SLOs using anti-windup integral clamping              |
| Latency Tracker  | Go                         | Computes sliding-window p50/p95/p99 latency metrics from live requests for PID feedback                      |
| Model Switcher   | Go                         | Performs hitless 5-stage model transitions with GPU memory accounting                                        |
| Traffic Analyzer | Go                         | Uses EMA request rate and coefficient-of-variation burst analysis to classify LOW, STEADY, and BURST regimes |
| Shadow Router    | Go                         | Executes asynchronous A/B inference comparisons at configurable sampling rates                               |
| Observability    | Prometheus + Grafana       | Exposes 15+ metrics including roofline utilization, cost modeling, PID state, and batch efficiency           |


## PID Tuning Rationale

| Gain | Value  | Rationale                                                                  |
|------|--------|----------------------------------------------------------------------------|
| Kp   | 0.5    | 50ms deviation -> batch size change of 25. Responsive without oscillation. |
| Ki   | 0.1    | Corrects sustained deviation. Small prevents windup during long bursts.    |
| Kd   | 0.05   | Dampens response when error is decreasing; prevents post-burst overshoot.  |

**Anti-windup ordering is mandatory**: integral is clamped to `[batchSizeMin, batchSizeMax]` **before** computing output. Clamping only the final output still allows the integral to accumulate unboundedly during a burst — after the burst ends, the integral term keeps the batch size at minimum for minutes. With pre-output clamping, the system recovers within 2–3 seconds.

## Model Variants

| Variant | Size   | Accuracy | Traffic Regime           | Est. Cost/1K Requests |
|---------|--------|----------|--------------------------|-----------------------|
| FP32    | 268 MB | 86.3%    | BURST (>1000 req/s)      | $0.01389              |
| FP16    | 134 MB | 85.8%    | STEADY (100–1000 req/s)  | $0.00670              |
| INT8    | 71 MB  | 84.9%    | LOW (<100 req/s)         | $0.00278              |

INT8 delivers **5× cost reduction** vs FP32 at low traffic with only 1.4% accuracy degradation.

## Prometheus Metrics

| Metric                               | Description                                |
|--------------------------------------|--------------------------------------------|
| `request_latency_ms`                 | Histogram: p50/p95/p99                     |
| `batch_size`                         | Current PID output (1–64)                  |
| `pid_integral_term`                  | Must stay in [1, 64] — anti-windup check   |
| `pid_error_signal`                   | p99 - SLO target                           |
| `batch_fill_rate`                    | actual/target batch size ratio             |
| `slo_violation_total`                | Requests exceeding 100ms                   |
| `model_variant_active`               | Active variant (fp32/fp16/int8)            |
| `traffic_regime`                     | Current regime (low/steady/burst)          |
| `arithmetic_intensity_flop_per_byte` | Roofline model x-axis                      |
| `memory_bandwidth_gbps`              | Achieved memory bandwidth                  |
| `compute_utilization_pct`            | GPU compute utilization                    |
| `cost_per_1k_requests_usd`           | Estimated cost per variant                 |

## Running Locally

### Tests (no Docker required)

```bash
# Go unit + integration tests with race detector
go test ./gateway/... -race

# Python unit tests
source .venv/bin/activate
python -m pytest executor/tests/ -v
```

### Full Stack

```bash
# Export ONNX models first
source .venv/bin/activate
python models/export_distilbert.py --output-dir /tmp/models

# Start all services
MODEL_DIR=/tmp/models docker compose up -d

# Inference request (normal priority — adaptive batcher)
curl -s -X POST http://localhost:8080/infer \
  -H "Content-Type: application/json" \
  -d '{"text": "This product is amazing!", "priority": 0}'

# High-priority request (bypasses batcher, direct to executor)
curl -s -X POST http://localhost:8080/infer \
  -H "Content-Type: application/json" \
  -d '{"text": "Urgent classification", "priority": 1}'

# System state summary
curl -s http://localhost:8080/metrics/summary | python3 -m json.tool

# Grafana dashboard
open http://localhost:3000
```

### Load Test (PID Anti-Windup Validation)

```bash
# Requires: vegeta (brew install vegeta)
# Phases: 100 req/s (30s) -> 2000 req/s (60s) -> 100 req/s (30s)
./benchmarks/load_test.sh

# After ramp-down, batch_size must recover to steady-state within 10 seconds.
# If it stays at 1 for >10s, anti-windup clamping is broken.
curl -s "http://localhost:9091/api/v1/query?query=batch_size"
curl -s "http://localhost:9091/api/v1/query?query=pid_integral_term"
```

## Project Structure

```text
adaptive-inference-server/
├── gateway/
│   ├── main.go                  # Entrypoint, metrics, PID and switcher loops
│   ├── batcher/
│   │   ├── batcher.go           # Channel-based adaptive batcher
│   │   └── pid.go               # PID controller w/ anti-windup
│   ├── control/
│   │   ├── traffic_analyzer.go  # EMA, CoV, regime classification
│   │   ├── model_switcher.go    # 5-step hitless state machine
│   │   └── shadow.go            # A/B shadow inference router
│   ├── latency/
│   │   └── tracker.go           # Sliding-window percentile tracker
│   ├── router/
│   │   └── router.go            # HTTP handler, priority lanes, gRPC client
│   ├── proto/                   # Generated protobuf Go code
│   └── tests/integration/       # In-process integration tests
├── executor/
│   ├── main.py                  # gRPC servicer
│   ├── model_registry.py        # Pre-loaded ONNX sessions
│   ├── onnx_executor.py         # Tokenization, batch inference
│   ├── hardware_metrics.py      # Roofline model, arithmetic intensity
│   └── tests/
├── models/
│   └── export_distilbert.py     # Export FP32/FP16/INT8 ONNX variants
├── proto/inference.proto        # gRPC service definition
├── grafana/                     # Auto-provisioned Grafana dashboard
├── benchmarks/load_test.sh      # vegeta ramp test
├── prometheus.yml
└── docker-compose.yml
```
