# scripts/quantize_onnx.py
"""
Quantize ONNX models to INT8 for smaller size and faster inference.

This applies post-training quantization to ONNX models.
For QAT models, this converts the already-trained quantization-aware weights.

Usage:
python scripts/quantize_onnx.py \
  --model checkpoints/onnx/student_fp32.onnx \
  --output checkpoints/onnx/student_fp32_int8.onnx
"""

import argparse
from pathlib import Path
import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Input ONNX model path")
    p.add_argument("--output", required=True, help="Output quantized ONNX model path")
    p.add_argument("--weight_type", choices=["int8", "uint8"], default="int8")
    args = p.parse_args()

    model_path = Path(args.model)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading model: {model_path}")
    print(f"Quantizing to {args.weight_type}...")

    # Dynamic quantization (weights only)
    quantize_dynamic(
        model_input=str(model_path),
        model_output=str(output_path),
        weight_type=QuantType.QInt8 if args.weight_type == "int8" else QuantType.QUInt8,
    )

    # Check sizes
    orig_size = model_path.stat().st_size / (1024 * 1024)
    quant_size = output_path.stat().st_size / (1024 * 1024)
    reduction = (1 - quant_size / orig_size) * 100

    print(f"\nOriginal size: {orig_size:.2f} MB")
    print(f"Quantized size: {quant_size:.2f} MB")
    print(f"Reduction: {reduction:.1f}%")
    print(f"Saved to: {output_path}")

if __name__ == "__main__":
    main()
