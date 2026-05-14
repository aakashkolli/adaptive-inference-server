#!/usr/bin/env python3
"""Export DistilBERT (text classification) to ONNX in FP32, FP16, and INT8.

Usage:
    python models/export_distilbert.py [--output-dir /models]

Output files:
    distilbert_fp32.onnx  (~268MB)
    distilbert_fp16.onnx  (~134MB)
    distilbert_int8.onnx  (~71MB)

Requirements:
    pip install optimum[onnxruntime] transformers torch

The export uses the Hugging Face `optimum` library for ONNX export and
quantization. DistilBERT-base-uncased-finetuned-sst-2-english is used as
the reference model (SST-2 binary sentiment classification).

Accuracy reference (from PRD.md):
    FP32: 86.3% acc, 268MB
    FP16: 85.8% acc, 134MB
    INT8: 84.9% acc,  71MB
"""

import argparse
import logging
import os
import shutil
import sys
import tempfile

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
TASK = "text-classification"


def export_fp32(output_dir: str) -> str:
    """Export DistilBERT to FP32 ONNX."""
    from optimum.onnxruntime import ORTModelForSequenceClassification
    from transformers import AutoTokenizer

    out_path = os.path.join(output_dir, "distilbert_fp32.onnx")
    with tempfile.TemporaryDirectory() as tmp:
        logger.info("Exporting FP32 ONNX model...")
        model = ORTModelForSequenceClassification.from_pretrained(
            MODEL_NAME,
            export=True,
        )
        model.save_pretrained(tmp)
        # Copy the main model file
        src = os.path.join(tmp, "model.onnx")
        if not os.path.exists(src):
            # Some optimum versions use a different name
            for fname in os.listdir(tmp):
                if fname.endswith(".onnx"):
                    src = os.path.join(tmp, fname)
                    break
        shutil.copy(src, out_path)

    size_mb = os.path.getsize(out_path) / 1e6
    logger.info("FP32 exported: %s (%.1fMB)", out_path, size_mb)
    return out_path


def export_fp16(fp32_path: str, output_dir: str) -> str:
    """Convert FP32 ONNX to FP16 using onnxmltools or onnxconverter-common."""
    import onnx
    from onnxmltools.utils.float16_converter import convert_float_to_float16

    out_path = os.path.join(output_dir, "distilbert_fp16.onnx")
    logger.info("Converting to FP16...")
    model = onnx.load(fp32_path)
    fp16_model = convert_float_to_float16(model, keep_io_types=True)
    onnx.save(fp16_model, out_path)

    size_mb = os.path.getsize(out_path) / 1e6
    logger.info("FP16 exported: %s (%.1fMB)", out_path, size_mb)
    return out_path


def export_int8(fp32_path: str, output_dir: str) -> str:
    """Quantize FP32 ONNX to INT8 using ONNX Runtime dynamic quantization."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out_path = os.path.join(output_dir, "distilbert_int8.onnx")
    logger.info("Quantizing to INT8 (dynamic)...")
    quantize_dynamic(
        model_input=fp32_path,
        model_output=out_path,
        weight_type=QuantType.QInt8,
        per_channel=False,  # per-channel gives better accuracy but requires calibration data
        reduce_range=False,
    )

    size_mb = os.path.getsize(out_path) / 1e6
    logger.info("INT8 exported: %s (%.1fMB)", out_path, size_mb)
    return out_path


def verify_model(model_path: str, variant: str) -> None:
    """Run a sample inference to verify the exported model."""
    import numpy as np
    import onnxruntime as ort
    from transformers import AutoTokenizer

    logger.info("Verifying %s...", variant)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    enc = tok(["This movie is great!"], padding=True, truncation=True,
               max_length=128, return_tensors="np")

    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    input_names = {inp.name for inp in sess.get_inputs()}
    feeds = {}
    if "input_ids" in input_names:
        feeds["input_ids"] = enc["input_ids"].astype(np.int64)
    if "attention_mask" in input_names:
        feeds["attention_mask"] = enc["attention_mask"].astype(np.int64)

    outputs = sess.run(None, feeds)
    logits = outputs[0][0]
    pred = ["NEGATIVE", "POSITIVE"][int(np.argmax(logits))]
    logger.info("  %s sample output: %s (logits=%s)", variant, pred, logits.tolist())


def main():
    parser = argparse.ArgumentParser(description="Export DistilBERT to ONNX variants")
    parser.add_argument(
        "--output-dir",
        default=os.getenv("MODEL_DIR", "/models"),
        help="Directory to write .onnx files (default: /models or $MODEL_DIR)",
    )
    parser.add_argument(
        "--skip-fp16",
        action="store_true",
        help="Skip FP16 conversion (requires onnxmltools)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        default=True,
        help="Run a sample inference on each exported model",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    logger.info("Exporting models to %s", args.output_dir)

    fp32_path = export_fp32(args.output_dir)

    if args.verify:
        verify_model(fp32_path, "fp32")

    if not args.skip_fp16:
        try:
            fp16_path = export_fp16(fp32_path, args.output_dir)
            if args.verify:
                verify_model(fp16_path, "fp16")
        except ImportError:
            logger.warning(
                "onnxmltools not installed; skipping FP16 export. "
                "Install with: pip install onnxmltools"
            )

    int8_path = export_int8(fp32_path, args.output_dir)
    if args.verify:
        verify_model(int8_path, "int8")

    logger.info("Export complete. Files in %s:", args.output_dir)
    for fname in sorted(os.listdir(args.output_dir)):
        if fname.endswith(".onnx"):
            size_mb = os.path.getsize(os.path.join(args.output_dir, fname)) / 1e6
            logger.info("  %s (%.1fMB)", fname, size_mb)


if __name__ == "__main__":
    main()
