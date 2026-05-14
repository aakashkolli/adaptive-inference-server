import logging
import os

import onnxruntime as ort

logger = logging.getLogger(__name__)

MODEL_SIZES_MB = {"fp32": 268, "fp16": 134, "int8": 71}
VARIANTS = ("fp32", "fp16", "int8")


class ModelRegistry:
    """Pre-loads all ONNX model variants at startup.

    Never loads models on the gRPC hot path — doing so would block responses.
    All variants are loaded before the gRPC server begins accepting requests.
    """

    def __init__(self, model_dir: str):
        self._model_dir = model_dir
        self._sessions: dict[str, ort.InferenceSession | None] = {}

    def load_all(self) -> None:
        """Pre-load all variants. Call once at startup before serving."""
        for variant in VARIANTS:
            path = os.path.join(self._model_dir, f"distilbert_{variant}.onnx")
            if not os.path.exists(path):
                logger.warning(
                    "Model %s not found; variant %s will return None on get()",
                    path,
                    variant,
                )
                self._sessions[variant] = None
                continue

            logger.info("Loading %s model from %s (%dMB)", variant, path, MODEL_SIZES_MB[variant])
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(
                path,
                sess_options=opts,
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
            self._sessions[variant] = sess
            logger.info("Loaded %s successfully", variant)

    def get(self, variant: str) -> ort.InferenceSession:
        """Return the session for the given variant.

        Raises KeyError for unknown variants (not ValueError) so callers can
        distinguish unknown-variant from loaded-but-None.
        """
        return self._sessions[variant]

    def all_loaded_variants(self) -> list[str]:
        return [v for v, s in self._sessions.items() if s is not None]
