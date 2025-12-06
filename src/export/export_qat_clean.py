# src/export/export_qat_clean.py
"""
Export QAT models to ONNX with quantization "baked in" to the weights.

This converts QuantLinear/QuantEmbedding back to regular Linear/Embedding
with the quantized weight values, so ONNX export is clean FP32 without
extra quantization ops.

Usage:
python src/export/export_qat_clean.py \
  --checkpoint checkpoints/qat_w4a32/best_qat_student.pt \
  --student_config configs/student_b.json \
  --out_path checkpoints/onnx/student_qat_w4a32_clean.onnx \
  --seq_len 128 \
  --weight_bits 4 \
  --act_bits 8
"""

import argparse
from pathlib import Path
import sys
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.models.student import build_student_from_json
from src.quant.lsq import prepare_qat_model, QuantLinear, QuantEmbedding

def load_checkpoint_state(path):
    ckpt = torch.load(path, map_location="cpu")
    if isinstance(ckpt, dict) and "model_state" in ckpt:
        return ckpt["model_state"]
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt["state_dict"]
    return ckpt

def fold_quantization(model):
    """
    Replace QuantLinear/QuantEmbedding with regular Linear/Embedding
    using the quantized weight values (one forward pass to get quantized weights).
    """
    replacements = []
    
    for name, module in model.named_modules():
        if isinstance(module, QuantLinear):
            # Get quantized weight by doing one forward pass through quantizer
            with torch.no_grad():
                w_quantized = module.weight_q(module.weight)
            
            # Create new Linear with quantized weights
            new_linear = nn.Linear(module.in_features, module.out_features, bias=module.use_bias)
            new_linear.weight.data = w_quantized.data
            if module.use_bias:
                new_linear.bias.data = module.bias_param.data
            
            replacements.append((name, new_linear))
            
        elif isinstance(module, QuantEmbedding):
            # Get quantized embedding weights
            with torch.no_grad():
                w_quantized = module.weight_q(module.weight)
            
            # Create new Embedding with quantized weights
            new_emb = nn.Embedding(module.num_embeddings, module.embedding_dim)
            new_emb.weight.data = w_quantized.data
            
            replacements.append((name, new_emb))
    
    # Apply replacements
    for name, new_module in replacements:
        parts = name.split('.')
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], new_module)
    
    print(f"Folded {len(replacements)} quantized modules into regular modules")
    return model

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
    p.add_argument("--weight_bits", type=int, default=8)
    p.add_argument("--act_bits", type=int, default=8)
    p.add_argument("--quantize_acts", action="store_true")
    args = p.parse_args()

    device = torch.device("cpu")

    # 1) Build student with QAT structure
    student = build_student_from_json(args.student_config)
    
    # 2) Load checkpoint first to check if it has act quantization
    state = load_checkpoint_state(args.checkpoint)
    
    # Auto-detect if activation quantization was used
    has_act_quant = any('act_q' in k for k in state.keys())
    if has_act_quant and not args.quantize_acts:
        print("Auto-detected activation quantization in checkpoint")
        args.quantize_acts = True
    
    print(f"Preparing QAT architecture: weight_bits={args.weight_bits}, act_bits={args.act_bits}, quantize_acts={args.quantize_acts}")
    prepare_qat_model(
        student,
        weight_bits=args.weight_bits,
        act_bits=args.act_bits,
        quantize_acts=args.quantize_acts,
        calibrate=False,
        calib_loader=None,
        calib_steps=0,
        device="cpu",
    )

    # 3) Now load the checkpoint
    student.load_state_dict(state, strict=True)
    print("Loaded QAT checkpoint")

    # 3) Fold quantization into weights
    print("Folding quantization into weights...")
    student = fold_quantization(student)
    
    student.eval()
    student.to(device)

    # 4) Wrap
    model = StudentWrapper(student).to(device)
    model.eval()

    # 5) Dummy inputs
    batch_size = 1
    seq_len = args.seq_len
    dummy_input_ids = torch.randint(low=0, high=50257, size=(batch_size, seq_len), dtype=torch.long, device=device)
    dummy_attention_mask = torch.ones_like(dummy_input_ids, device=device)

    # 6) Export clean ONNX (no quant ops)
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
