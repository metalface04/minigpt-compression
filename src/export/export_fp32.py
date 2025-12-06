# src/export/export_fp32.py
"""
Export FP32 student model (distilled, not quantized) to ONNX.

Usage:
python src/export/export_fp32.py \
  --checkpoint checkpoints/distill/best_student_distill.pt \
  --student_config configs/student_b.json \
  --out_path checkpoints/onnx/student_fp32.onnx \
  --seq_len 128
"""

import argparse
from pathlib import Path
import sys
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.models.student import build_student_from_json

def load_checkpoint_state(path):
    ckpt = torch.load(path, map_location="cpu")
    if isinstance(ckpt, dict) and "model_state" in ckpt:
        return ckpt["model_state"]
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt["state_dict"]
    return ckpt

class StudentWrapper(nn.Module):
    def __init__(self, student):
        super().__init__()
        self.student = student

    def forward(self, input_ids, attention_mask):
        out = self.student(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        if isinstance(out, dict):
            logits = out["logits"]
        else:
            logits = out[0]
        return logits

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--student_config", default="configs/student_b.json")
    p.add_argument("--out_path", required=True)
    p.add_argument("--seq_len", type=int, default=128)
    args = p.parse_args()

    device = torch.device("cpu")

    # Build student model
    student = build_student_from_json(args.student_config)
    
    # Load checkpoint
    state = load_checkpoint_state(args.checkpoint)
    
    # Filter out distillation-specific keys (hidden_projections, etc.)
    filtered_state = {k: v for k, v in state.items() if not k.startswith('hidden_projections')}
    
    student.load_state_dict(filtered_state, strict=False)
    print(f"Loaded FP32 checkpoint (filtered {len(state) - len(filtered_state)} distillation keys)")

    student.eval()
    student.to(device)

    # Wrap for ONNX export
    model = StudentWrapper(student).to(device)
    model.eval()

    # Dummy inputs
    batch_size = 1
    seq_len = args.seq_len
    dummy_input_ids = torch.randint(low=0, high=50257, size=(batch_size, seq_len), dtype=torch.long, device=device)
    dummy_attention_mask = torch.ones_like(dummy_input_ids, device=device)

    # Export to ONNX
    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Exporting to ONNX: {out_path}")
    torch.onnx.export(
        model,
        (dummy_input_ids, dummy_attention_mask),
        str(out_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logits": {0: "batch", 1: "seq"},
        },
    )
    print("Export finished.")

if __name__ == "__main__":
    main()
