"""Python ONNX inference executor — gRPC server.

Startup sequence (order is mandatory):
  1. ModelRegistry.load_all()  — pre-loads ALL model variants before binding port
  2. gRPC server starts        — only then do we accept requests

Rationale: loading models on the gRPC hot path would block responses for seconds.
All variants (FP32/FP16/INT8) are loaded at startup so get() is O(1) dict lookup.
"""

import logging
import os
import signal
import sys
from concurrent import futures

import grpc

# Fix import path for proto files
sys.path.insert(0, os.path.dirname(__file__))

from hardware_metrics import HardwareMetricsCollector
from model_registry import ModelRegistry
from onnx_executor import ONNXExecutor
from proto import inference_pb2, inference_pb2_grpc

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


class InferenceServicer(inference_pb2_grpc.InferenceServiceServicer):
    """gRPC servicer that delegates inference to ONNXExecutor.

    The servicer is stateless — all state lives in the registry and executor.
    """

    def __init__(self, executor: ONNXExecutor):
        self._executor = executor

    def BatchInfer(
        self,
        request: inference_pb2.BatchInferenceRequest,
        context: grpc.ServicerContext,
    ) -> inference_pb2.BatchInferenceResponse:
        variant = request.model_variant or "fp32"
        texts = [r.text for r in request.requests]
        request_ids = [r.request_id for r in request.requests]

        try:
            result = self._executor.run_batch(texts, variant)
        except KeyError:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"unknown variant: {variant}")
            return inference_pb2.BatchInferenceResponse()
        except Exception as e:
            logger.error("inference error: %s", e, exc_info=True)
            context.abort(grpc.StatusCode.INTERNAL, str(e))
            return inference_pb2.BatchInferenceResponse()

        pb_results = []
        for i, (logits, cls, conf) in enumerate(
            zip(result.logits, result.predicted_classes, result.confidences)
        ):
            pb_results.append(
                inference_pb2.InferenceResult(
                    request_id=request_ids[i] if i < len(request_ids) else "",
                    logits=[float(v) for v in logits],
                    predicted_class=cls,
                    confidence=float(conf),
                )
            )

        hw = result.hw_metrics
        pb_hw = inference_pb2.HardwareMetrics(
            memory_bandwidth_gbps=float(hw.memory_bandwidth_gbps),
            memory_bandwidth_utilization_pct=float(hw.memory_bandwidth_utilization_pct),
            compute_utilization_pct=float(hw.compute_utilization_pct),
            arithmetic_intensity=float(hw.arithmetic_intensity_flop_per_byte),
            roofline_region=hw.roofline_region,
            relative_memory_pressure=float(hw.relative_memory_pressure),
        )

        return inference_pb2.BatchInferenceResponse(
            results=pb_results,
            hw_metrics=pb_hw,
            inference_latency_ms=float(result.inference_latency_ms),
        )


def serve():
    model_dir = os.getenv("MODEL_DIR", "/models")
    grpc_addr = os.getenv("GRPC_ADDR", "[::]:50051")
    max_workers = int(os.getenv("GRPC_WORKERS", "4"))

    hw_spec = {
        "peak_flops_gflops": float(os.getenv("HW_PEAK_FLOPS_GFLOPS", "14000")),
        "peak_bw_gbps": float(os.getenv("HW_PEAK_BW_GBPS", "900")),
    }

    # Step 1: Pre-load all model variants — MUST complete before gRPC server starts.
    logger.info("Loading all model variants from %s", model_dir)
    registry = ModelRegistry(model_dir=model_dir)
    registry.load_all()
    loaded = registry.all_loaded_variants()
    logger.info("Loaded variants: %s", loaded)

    hw_collector = HardwareMetricsCollector(hw_spec)
    executor = ONNXExecutor(registry=registry, hw_collector=hw_collector)

    servicer = InferenceServicer(executor=executor)

    # Step 2: Start gRPC server after all models are loaded.
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_workers))
    inference_pb2_grpc.add_InferenceServiceServicer_to_server(servicer, server)
    server.add_insecure_port(grpc_addr)
    server.start()
    logger.info("gRPC server listening on %s", grpc_addr)

    def _shutdown(signum, frame):
        logger.info("shutting down gRPC server...")
        server.stop(grace=5)
        sys.exit(0)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    server.wait_for_termination()


if __name__ == "__main__":
    serve()
