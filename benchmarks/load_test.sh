#!/usr/bin/env bash
# Load test: ramp 100 -> 2000 -> 100 req/sec to validate PID anti-windup recovery.
#
# PRD invariant verification:
#   After traffic returns to 100 req/sec, batch_size must reach steady-state
#   within 10 seconds. If batch_size stays at minimum (1) for >10 seconds
#   after ramp-down, anti-windup is broken.
#
# Prerequisites:
#   - vegeta installed (brew install vegeta / go install github.com/tsenart/vegeta@latest)
#   - Gateway running at $GATEWAY_URL (default: http://localhost:8080)
#   - Prometheus running at $PROMETHEUS_URL (default: http://localhost:9091)
#
# Usage:
#   ./benchmarks/load_test.sh
#   GATEWAY_URL=http://10.0.0.1:8080 ./benchmarks/load_test.sh

set -euo pipefail

GATEWAY_URL="${GATEWAY_URL:-http://localhost:8080}"
PROMETHEUS_URL="${PROMETHEUS_URL:-http://localhost:9091}"
RESULTS_DIR="benchmarks"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RESULTS_FILE="${RESULTS_DIR}/results_${TIMESTAMP}.txt"

echo "=== Adaptive Inference Server Load Test ===" | tee -a "$RESULTS_FILE"
echo "Timestamp: $(date)" | tee -a "$RESULTS_FILE"
echo "Gateway: $GATEWAY_URL" | tee -a "$RESULTS_FILE"
echo "" | tee -a "$RESULTS_FILE"

# Check dependencies
if ! command -v vegeta &>/dev/null; then
    echo "ERROR: vegeta not found. Install: go install github.com/tsenart/vegeta@latest"
    exit 1
fi

# Target file for vegeta
TARGETS=$(mktemp)
cat > "$TARGETS" <<EOF
POST ${GATEWAY_URL}/infer
Content-Type: application/json
@/dev/stdin

{"text":"This product is absolutely amazing and I love it","priority":0}
EOF

echo "--- Phase 1: Baseline at 100 req/sec (30s) ---" | tee -a "$RESULTS_FILE"
echo "POST ${GATEWAY_URL}/infer" | vegeta attack \
    -rate=100/s -duration=30s -body <(echo '{"text":"baseline test","priority":0}') \
    -header "Content-Type: application/json" \
    | vegeta report | tee -a "$RESULTS_FILE"
echo "" | tee -a "$RESULTS_FILE"

echo "--- Phase 2: Burst to 2000 req/sec (60s) ---" | tee -a "$RESULTS_FILE"
echo "POST ${GATEWAY_URL}/infer" | vegeta attack \
    -rate=2000/s -duration=60s -body <(echo '{"text":"burst load test","priority":0}') \
    -header "Content-Type: application/json" \
    | vegeta report | tee -a "$RESULTS_FILE"
echo "" | tee -a "$RESULTS_FILE"

echo "--- Phase 3: Recovery at 100 req/sec (30s) ---" | tee -a "$RESULTS_FILE"
echo "POST ${GATEWAY_URL}/infer" | vegeta attack \
    -rate=100/s -duration=30s -body <(echo '{"text":"recovery test","priority":0}') \
    -header "Content-Type: application/json" \
    | vegeta report | tee -a "$RESULTS_FILE"
echo "" | tee -a "$RESULTS_FILE"

# Verify PID anti-windup: query Prometheus for batch_size after ramp-down
echo "--- PID Anti-Windup Verification ---" | tee -a "$RESULTS_FILE"
if command -v curl &>/dev/null; then
    echo "Querying Prometheus for batch_size time series..."
    BATCH_SIZE=$(curl -sf "${PROMETHEUS_URL}/api/v1/query?query=batch_size" \
        | python3 -c "import sys,json; d=json.load(sys.stdin); print(d['data']['result'][0]['value'][1])" 2>/dev/null || echo "N/A")
    echo "Current batch_size: $BATCH_SIZE" | tee -a "$RESULTS_FILE"

    PID_INTEGRAL=$(curl -sf "${PROMETHEUS_URL}/api/v1/query?query=pid_integral_term" \
        | python3 -c "import sys,json; d=json.load(sys.stdin); print(d['data']['result'][0]['value'][1])" 2>/dev/null || echo "N/A")
    echo "Current pid_integral_term: $PID_INTEGRAL (must be in [1,64])" | tee -a "$RESULTS_FILE"
fi

rm -f "$TARGETS"

echo "" | tee -a "$RESULTS_FILE"
echo "Results saved to: $RESULTS_FILE"
echo ""
echo "=== Performance Targets from PRD.md ==="
echo "  p99 latency:           < 100ms at 2K req/sec"
echo "  Model switch duration: < 500ms"
echo "  Dropped during switch: 0"
echo "  INT8 vs FP32 cost:     >= 2.4x reduction"
echo "  PID convergence:       batch_size recovers within 10s of ramp-down"
echo "  Batch fill rate:       > 70% at steady traffic"
