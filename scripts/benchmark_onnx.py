# scripts/benchmark_onnx.py
"""
Benchmark ONNX Student models with ONNX Runtime.

Measures:
- mean latency per forward pass
- tokens per second

Usage example:

python scripts/benchmark_onnx.py \
  --model checkpoints/onnx/student_fp32.onnx \
  --seq_len 128 \
  --batch_size 1 \
  --warmup 10 \
  --steps 100 \
  --device cuda

Change --model to each ONNX file to compare.
"""

import argparse
import time
import numpy as np
import onnxruntime as ort

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--seq_len", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--vocab_size", type=int, default=50257)
    args = p.parse_args()

    providers = None
    if args.device == "cuda":
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]

    print(f"Loading ONNX model: {args.model}")
    sess_options = ort.SessionOptions()
    sess = ort.InferenceSession(args.model, sess_options, providers=providers)

    input_name_ids = "input_ids"
    input_name_mask = "attention_mask"
    output_name = sess.get_outputs()[0].name

    batch = args.batch_size
    seq_len = args.seq_len
    vocab = args.vocab_size

    # random input (we just care about speed, not correctness here)
    rng = np.random.default_rng(0)
    input_ids = rng.integers(low=0, high=vocab, size=(batch, seq_len), dtype=np.int64)
    attention_mask = np.ones_like(input_ids, dtype=np.int64)

    # warmup
    print("Warmup...")
    for _ in range(args.warmup):
        _ = sess.run([output_name], {
            input_name_ids: input_ids,
            input_name_mask: attention_mask,
        })

    # timed runs
    print("Benchmarking...")
    start = time.time()
    for _ in range(args.steps):
        _ = sess.run([output_name], {
            input_name_ids: input_ids,
            input_name_mask: attention_mask,
        })
    end = time.time()

    total_time = end - start
    avg_time = total_time / args.steps
    tokens_per_step = batch * seq_len
    tokens_per_sec = (tokens_per_step * args.steps) / total_time

    print(f"Model: {args.model}")
    print(f"Device: {args.device}")
    print(f"Batch size: {batch}, Seq len: {seq_len}, Steps: {args.steps}")
    print(f"Average latency per step: {avg_time * 1000:.2f} ms")
    print(f"Throughput: {tokens_per_sec:.2f} tokens/sec")

if __name__ == "__main__":
    main()
