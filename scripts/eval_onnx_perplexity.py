# scripts/eval_onnx_perplexity.py
"""
Evaluate perplexity of ONNX models on a validation dataset.

Usage:
python scripts/eval_onnx_perplexity.py \
  --model checkpoints/onnx/student_fp32_int8.onnx \
  --data data/score_input_ids.pt \
  --batch_size 1
"""

import argparse
import torch
import numpy as np
import onnxruntime as ort
from pathlib import Path
from tqdm import tqdm
import math

def compute_perplexity(model_path, data_path, batch_size=1, max_samples=None, device="cpu"):
    """Compute perplexity on tokenized data."""
    
    # Load ONNX model
    providers = ["CPUExecutionProvider"] if device == "cpu" else ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = ort.InferenceSession(str(model_path), providers=providers)
    
    # Load data
    print(f"Loading data from {data_path}")
    blocks = torch.load(data_path, map_location="cpu")
    
    if isinstance(blocks, list):
        # Convert list of lists to tensor
        blocks = torch.tensor(blocks, dtype=torch.long)
    
    if max_samples:
        blocks = blocks[:max_samples]
    
    print(f"Evaluating on {len(blocks)} sequences")
    
    total_loss = 0.0
    total_tokens = 0
    
    # Process in batches
    for i in tqdm(range(0, len(blocks), batch_size), desc="Evaluating"):
        batch = blocks[i:i+batch_size]
        
        if batch.dim() == 1:
            batch = batch.unsqueeze(0)
        
        # Prepare inputs
        input_ids = batch.numpy().astype(np.int64)
        attention_mask = np.ones_like(input_ids)
        
        # Run inference
        outputs = sess.run(
            None,
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
        )
        
        logits = torch.from_numpy(outputs[0])  # (batch, seq_len, vocab_size)
        
        # Compute cross-entropy loss
        # Shift logits and labels for next-token prediction
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = batch[..., 1:].contiguous()
        
        # Flatten for loss computation
        loss_fct = torch.nn.CrossEntropyLoss(reduction='sum')
        loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1)
        )
        
        total_loss += loss.item()
        total_tokens += shift_labels.numel()
    
    # Compute perplexity
    avg_loss = total_loss / total_tokens
    perplexity = math.exp(avg_loss)
    
    return perplexity, avg_loss

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Path to ONNX model")
    p.add_argument("--data", default="data/score_input_ids.pt", help="Path to tokenized data")
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--max_samples", type=int, default=None, help="Max number of samples to evaluate")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = p.parse_args()
    
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        return
    
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"Error: Data not found at {data_path}")
        print("Run: python scripts/make_scoring_data.py to generate evaluation data")
        return
    
    print(f"Model: {model_path}")
    print(f"Device: {args.device}")
    print("-" * 50)
    
    perplexity, avg_loss = compute_perplexity(
        model_path,
        data_path,
        batch_size=args.batch_size,
        max_samples=args.max_samples,
        device=args.device
    )
    
    print("-" * 50)
    print(f"Average Loss: {avg_loss:.4f}")
    print(f"Perplexity: {perplexity:.2f}")
    
    # Get file size
    size_mb = model_path.stat().st_size / (1024 * 1024)
    print(f"Model Size: {size_mb:.2f} MB")

if __name__ == "__main__":
    main()
