#!/usr/bin/env python3
"""
Exports and INT8-quantizes a fine-tuned LayoutLMv3 token classification model to ONNX.
Run once before starting main_pipeline.py or batch_benchmark.py.
"""

from pathlib import Path
from optimum.onnxruntime import ORTModelForTokenClassification, ORTQuantizer
from optimum.onnxruntime.configuration import AutoQuantizationConfig
from transformers import AutoProcessor

# Swap this path if you have your own locally fine-tuned LayoutLMv3 checkpoint
MODEL_ID = "Theivaprakasham/layoutlmv3-finetuned-invoice"
EXPORT_DIR = Path("layoutlmv3_onnx_fp32")
QUANT_DIR = Path("layoutlmv3_onnx_int8")


def main():
    EXPORT_DIR.mkdir(exist_ok=True)
    QUANT_DIR.mkdir(exist_ok=True)

    print(f"[1/3] Loading processor for {MODEL_ID}...")
    processor = AutoProcessor.from_pretrained(MODEL_ID, apply_ocr=False)
    processor.save_pretrained(QUANT_DIR)

    print(f"[2/3] Exporting {MODEL_ID} to ONNX FP32...")
    ort_model = ORTModelForTokenClassification.from_pretrained(MODEL_ID, export=True)
    ort_model.save_pretrained(EXPORT_DIR)

    print("[3/3] Quantizing ONNX model to INT8...")
    quantizer = ORTQuantizer.from_pretrained(EXPORT_DIR)
    qconfig = AutoQuantizationConfig.avx512_vnni(is_static=False, per_channel=False)
    quantizer.quantize(save_dir=QUANT_DIR, quantization_config=qconfig)

    print(f"\nSUCCESS: Quantized LayoutLMv3 saved to {QUANT_DIR.resolve()}")


if __name__ == "__main__":
    main()
