import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hardware_metrics import HardwareMetrics, HardwareMetricsCollector

# ANTI-VIBE GATE — HardwareMetricsCollector
# 1. INVARIANTS: Enforces PRD invariant 6: hardware metrics emitted per batch.
#    roofline_region is always "compute_bound" or "memory_bound".
# 2. CRASH SAFETY: Stateless collector; crash loses only in-flight batch metrics.
# 3. CONTENTION: Pure computation, no shared state, O(1) per call.
# 4. ADVERSARIAL:
#    (a) batch_size=1, inference_time_ms very small: guarded by max(..., 1e-9)
#    (b) inference_time_ms=0: guarded, no ZeroDivisionError
#    (c) unknown variant: KeyError raised clearly from dict lookup
# 5. OBSERVABILITY: arithmetic_intensity_flop_per_byte shows roofline position.


def make_collector():
    return HardwareMetricsCollector({"peak_flops_gflops": 14000, "peak_bw_gbps": 900})


def test_returns_hardware_metrics():
    c = make_collector()
    m = c.collect("fp32", batch_size=8, seq_len=128, inference_time_ms=50.0)
    assert isinstance(m, HardwareMetrics)


def test_roofline_region_valid():
    c = make_collector()
    for variant in ["fp32", "fp16", "int8"]:
        m = c.collect(variant, batch_size=4, seq_len=128, inference_time_ms=30.0)
        assert m.roofline_region in ("compute_bound", "memory_bound")


def test_relative_memory_pressure():
    c = make_collector()
    fp32 = c.collect("fp32", 8, 128, 50.0)
    int8 = c.collect("int8", 8, 128, 20.0)
    assert fp32.relative_memory_pressure > int8.relative_memory_pressure
    assert int8.relative_memory_pressure == 1.0


def test_bandwidth_positive():
    c = make_collector()
    m = c.collect("fp16", 8, 128, 40.0)
    assert m.memory_bandwidth_gbps > 0
    assert m.compute_utilization_pct > 0
    assert m.arithmetic_intensity_flop_per_byte > 0


def test_int8_higher_arithmetic_intensity_than_fp32():
    # INT8 has fewer bytes accessed -> higher arithmetic intensity for same FLOPs
    c = make_collector()
    fp32 = c.collect("fp32", 8, 128, 50.0)
    int8 = c.collect("int8", 8, 128, 50.0)
    assert int8.arithmetic_intensity_flop_per_byte > fp32.arithmetic_intensity_flop_per_byte


def test_zero_inference_time_no_crash():
    c = make_collector()
    m = c.collect("fp32", 4, 128, 0.0)
    assert m.memory_bandwidth_gbps > 0


def test_all_variants_supported():
    c = make_collector()
    for v in ["fp32", "fp16", "int8"]:
        m = c.collect(v, 1, 64, 10.0)
        assert m is not None


def test_memory_bandwidth_utilization_pct_in_range():
    c = make_collector()
    for v in ["fp32", "fp16", "int8"]:
        m = c.collect(v, 8, 128, 50.0)
        # Must be a non-negative percentage; may exceed 100 for estimated values
        assert m.memory_bandwidth_utilization_pct >= 0.0


def test_memory_bandwidth_utilization_pct_scales_with_batch():
    # Larger batch -> more bytes accessed per unit time (if time is same) -> higher BW util
    c = make_collector()
    m1 = c.collect("fp32", batch_size=1, seq_len=128, inference_time_ms=10.0)
    m8 = c.collect("fp32", batch_size=8, seq_len=128, inference_time_ms=10.0)
    assert m8.memory_bandwidth_utilization_pct > m1.memory_bandwidth_utilization_pct


def test_batch_size_scaling_arithmetic_intensity_invariant():
    # Arithmetic intensity does NOT change with batch_size — it depends only on
    # flops/byte ratio, which is determined by the model variant and sequence length.
    c = make_collector()
    m1 = c.collect("fp32", batch_size=1, seq_len=128, inference_time_ms=10.0)
    m8 = c.collect("fp32", batch_size=8, seq_len=128, inference_time_ms=10.0)
    # AI should be identical regardless of batch size
    assert abs(m1.arithmetic_intensity_flop_per_byte - m8.arithmetic_intensity_flop_per_byte) < 1e-6


def test_int8_lowest_relative_memory_pressure():
    c = make_collector()
    fp32 = c.collect("fp32", 4, 128, 50.0)
    fp16 = c.collect("fp16", 4, 128, 30.0)
    int8 = c.collect("int8", 4, 128, 15.0)
    assert int8.relative_memory_pressure < fp16.relative_memory_pressure
    assert fp16.relative_memory_pressure < fp32.relative_memory_pressure
    assert int8.relative_memory_pressure == 1.0
