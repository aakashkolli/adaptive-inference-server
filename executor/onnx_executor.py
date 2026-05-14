import time
from dataclasses import dataclass, field
from typing import List

import numpy as np

from hardware_metrics import HardwareMetrics, HardwareMetricsCollector

CLASSES = ["negative", "positive"]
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
    """Runs ONNX batch inference.

    Hardware metrics are always populated — even for empty batches —
    because the gRPC response requires them (PRD invariant 6).
    Tokenizer is lazily loaded to avoid import cost in unit tests.
    """

    def __init__(self, registry, hw_collector: HardwareMetricsCollector):
        self.registry = registry
        self.hw_collector = hw_collector
        self._tokenizer = None

    def _get_tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        return self._tokenizer

    def run_batch(self, texts: List[str], variant: str) -> BatchResult:
        t0 = time.perf_counter()
        session = self.registry.get(variant)
        batch_size = max(len(texts), 1)

        logits_arr: np.ndarray
        seq_len: int

        if texts and session is not None:
            tok = self._get_tokenizer()
            enc = tok(
                texts,
                padding=True,
                truncation=True,
                max_length=MAX_SEQ_LEN,
                return_tensors="np",
            )
            input_ids = enc["input_ids"].astype(np.int64)
            attention_mask = enc["attention_mask"].astype(np.int64)
            seq_len = input_ids.shape[1]

            input_names = {inp.name for inp in session.get_inputs()}
            feeds: dict = {}
            if "input_ids" in input_names:
                feeds["input_ids"] = input_ids
            if "attention_mask" in input_names:
                feeds["attention_mask"] = attention_mask

            outputs = session.run(None, feeds)
            logits_arr = outputs[0]  # shape [batch, num_classes]
        else:
            logits_arr = np.zeros((len(texts), 2), dtype=np.float32)
            seq_len = MAX_SEQ_LEN

        elapsed_ms = (time.perf_counter() - t0) * 1000

        result_logits: List[List[float]] = []
        predicted_classes: List[str] = []
        confidences: List[float] = []

        for i in range(len(texts)):
            row = logits_arr[i].tolist()
            result_logits.append(row)
            pred_idx = int(np.argmax(row))
            predicted_classes.append(CLASSES[pred_idx] if pred_idx < len(CLASSES) else "unknown")
            exp_vals = np.exp(np.array(row) - np.max(row))
            probs = (exp_vals / exp_vals.sum()).tolist()
            confidences.append(probs[pred_idx])

        hw = self.hw_collector.collect(
            variant, batch_size, seq_len, max(elapsed_ms, 0.001)
        )

        return BatchResult(
            request_ids=[],
            logits=result_logits,
            predicted_classes=predicted_classes,
            confidences=confidences,
            hw_metrics=hw,
            inference_latency_ms=elapsed_ms,
        )
