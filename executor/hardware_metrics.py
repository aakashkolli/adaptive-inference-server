from dataclasses import dataclass


@dataclass
class HardwareMetrics:
    memory_bandwidth_gbps: float
    memory_bandwidth_utilization_pct: float  # achieved / peak × 100
    compute_utilization_pct: float
    arithmetic_intensity_flop_per_byte: float
    roofline_region: str  # "compute_bound" | "memory_bound"
    relative_memory_pressure: float  # normalized to INT8=1.0


class HardwareMetricsCollector:
    # DistilBERT FLOPs per token (approximate, from model architecture)
    # 2 * hidden_size * seq_len * num_layers * (attention + FFN)
    DISTILBERT_FLOPS_PER_TOKEN = {
        "fp32": 4.3e9,
        "fp16": 4.3e9,
        "int8": 4.3e9,
    }

    # Memory traffic per inference (weights + activations)
    DISTILBERT_BYTES_PER_INFERENCE = {
        "fp32": 268e6,
        "fp16": 134e6,
        "int8": 71e6,
    }

    RELATIVE_MEMORY_PRESSURE = {"fp32": 2.8, "fp16": 1.5, "int8": 1.0}

    def __init__(self, hw_spec: dict):
        self.peak_flops_gflops = hw_spec.get("peak_flops_gflops", 14000)
        self.peak_bw_gbps = hw_spec.get("peak_bw_gbps", 900)
        # Ridge point: FLOP/byte at which compute and memory bounds are equal
        self.ridge_point = (self.peak_flops_gflops * 1e9) / (self.peak_bw_gbps * 1e9)

    def collect(
        self,
        variant: str,
        batch_size: int,
        seq_len: int,
        inference_time_ms: float,
    ) -> HardwareMetrics:
        flops = self.DISTILBERT_FLOPS_PER_TOKEN[variant] * seq_len * batch_size
        bytes_accessed = self.DISTILBERT_BYTES_PER_INFERENCE[variant] * batch_size

        # Guard against division by zero
        time_sec = max(inference_time_ms / 1000.0, 1e-9)

        ai = flops / bytes_accessed  # arithmetic intensity (FLOP/byte)
        achieved_flops_per_sec = flops / time_sec
        achieved_bw = bytes_accessed / time_sec

        compute_util = (achieved_flops_per_sec / (self.peak_flops_gflops * 1e9)) * 100
        bw_util = (achieved_bw / (self.peak_bw_gbps * 1e9)) * 100

        return HardwareMetrics(
            memory_bandwidth_gbps=achieved_bw / 1e9,
            memory_bandwidth_utilization_pct=bw_util,
            compute_utilization_pct=compute_util,
            arithmetic_intensity_flop_per_byte=ai,
            roofline_region=(
                "compute_bound" if ai > self.ridge_point else "memory_bound"
            ),
            relative_memory_pressure=self.RELATIVE_MEMORY_PRESSURE[variant],
        )
