# 📋 MiniGPT Compression Pipeline

Learning-based model compression for GPT models using knowledge distillation and quantization-aware training (QAT).

## 🎯 Overview

This project demonstrates a complete pipeline for compressing large language models:
1. **Knowledge Distillation**: Compress GPT-2 to a smaller student model
2. **Quantization-Aware Training (QAT)**: Further compress using learned quantization with LSQ
3. **ONNX Export & Deployment**: Export to ONNX with INT8 quantization

**Final Result**: **75% size reduction** (270 MB → 68 MB) with **3.7x better perplexity** (4824 → 1320) and **similar inference speed**

---

## 📊 Results Summary

| Model | Perplexity ↓ | Size | Latency | Throughput | Note |
|-------|--------------|------|---------|------------|------|
| **FP32→INT8** | 4824.18 | 68.09 MB | 25.14 ms | 5092 tok/s | Post-training quant |
| **QAT W8A32→INT8** | 1319.13 | 68.09 MB | 25.27 ms | 5065 tok/s | 8-bit weights |
| **QAT W4A32→INT8** | **1320.23** | **68.09 MB** | **25.04 ms** | **5111 tok/s** | **🏆 Fastest** |
| **QAT W4A8→INT8** | 1320.16 | 68.09 MB | 27.74 ms | 4614 tok/s | 4-bit W+A |
| **QAT W8A8→INT8** | 3045.71 | 68.09 MB | 25.57 ms | 5006 tok/s | 8-bit W+A |

*Evaluated on WikiText-2 test set*

---

## 🗂️ Project Structure

```
minigpt-compression/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── .gitignore                   # Git ignore rules
│
├── configs/
│   └── student_b.json          # Student model architecture config
│
├── src/
│   ├── models/
│   │   └── student.py          # Student model implementation
│   ├── train/
│   │   ├── distill_train.py    # Knowledge distillation training
│   │   └── qat_train.py        # Quantization-aware training
│   ├── quant/
│   │   └── lsq.py              # LSQ quantization implementation
│   └── export/
│       └── export_qat_clean.py # ✅ ONNX export (quantization folded)
│
└── scripts/
    ├── make_scoring_data.py    # Generate calibration/eval data
    ├── quantize_onnx.py        # Post-export INT8 quantization
    ├── benchmark_onnx.py       # Latency/throughput benchmarks
    └── eval_onnx_perplexity.py # Perplexity evaluation
```

---

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/minigpt-compression.git
cd minigpt-compression

# Create virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### Run Full Pipeline

```powershell
# 1. Knowledge Distillation (~2-3 hours on GPU)
python src/train/distill_train.py `
  --train_dataset wikitext `
  --train_subset 0.01 `
  --out_dir checkpoints/distill `
  --batch_size 16 `
  --seq_len 512 `
  --epochs 4 `
  --lr 2e-4 `
  --tau 2.0 `
  --alpha 1.0 `
  --beta 2.0 `
  --gamma 1.0 `
  --delta 0.5

# 2. Generate Calibration Data
python scripts/make_scoring_data.py `
  --dataset wikitext `
  --subset 0.005 `
  --seq_len 512 `
  --out data/score_input_ids.pt

# 3. Quantization-Aware Training (~30 min on GPU)
python src/train/qat_train.py `
  --student_config configs/student_b.json `
  --init_checkpoint checkpoints/distill/best_student_distill.pt `
  --data_file data/score_input_ids.pt `
  --weight_bits 4 `
  --act_bits 32 `
  --epochs 5 `
  --lr 1e-5 `
  --batch_size 4 `
  --out_dir checkpoints/qat_w4a32

# 4. Export to ONNX
python src/export/export_fp32.py `
  --checkpoint checkpoints/distill/best_student_distill.pt `
  --student_config configs/student_b.json `
  --out_path checkpoints/onnx/student_fp32.onnx `
  --seq_len 128

python src/export/export_qat_clean.py `
  --checkpoint checkpoints/qat_w4a32/best_qat_student.pt `
  --student_config configs/student_b.json `
  --out_path checkpoints/onnx/student_qat_w4a32_clean.onnx `
  --seq_len 128 `
  --weight_bits 4 `
  --act_bits 32

# 5. Quantize to INT8
python scripts/quantize_onnx.py `
  --model checkpoints/onnx/student_fp32.onnx `
  --output checkpoints/onnx_quantized/student_fp32_int8.onnx

python scripts/quantize_onnx.py `
  --model checkpoints/onnx/student_qat_w4a32_clean.onnx `
  --output checkpoints/onnx_quantized/student_qat_w4a32_clean_int8.onnx

# 6. Evaluate
python scripts/eval_onnx_perplexity.py `
  --model checkpoints/onnx_quantized/student_fp32_int8.onnx `
  --data data/wikitext_test_clean.pt `
  --batch_size 4

python scripts/benchmark_onnx.py `
  --model checkpoints/onnx_quantized/student_qat_w4a32_clean_int8.onnx `
  --seq_len 128 --batch_size 1 --warmup 10 --steps 100 --device cpu
```

---

## 📖 Detailed Pipeline

### Phase 1: Knowledge Distillation

Train a smaller student model using GPT-2 as the teacher.

**File**: `src/train/distill_train.py`

**Command**:
```powershell
python src/train/distill_train.py `
  --train_dataset wikitext `
  --train_subset 0.01 `
  --out_dir checkpoints/distill `
  --batch_size 16 `
  --seq_len 512 `
  --epochs 4 `
  --lr 2e-4 `
  --tau 2.0 `
  --alpha 1.0 `
  --beta 2.0 `
  --gamma 1.0 `
  --delta 0.5
```

**Output**: `checkpoints/distill/best_student_distill.pt` (544 MB)

---

### Phase 2: Generate Calibration Data

Create a small dataset for QAT fine-tuning.

**File**: `scripts/make_scoring_data.py`

**Command**:
```powershell
python scripts/make_scoring_data.py `
  --dataset wikitext `
  --subset 0.005 `
  --seq_len 128 `
  --out data/score_input_ids.pt
```

**Output**: `data/score_input_ids.pt` (84 sequences)

---

### Phase 3: Quantization-Aware Training (QAT)

Fine-tune the model with quantization using LSQ (Learned Step Size Quantization).

**File**: `src/train/qat_train.py`

**Commands**:

```powershell
# W8A32 (8-bit weights, 32-bit activations)
python src/train/qat_train.py `
  --student_config configs/student_b.json `
  --init_checkpoint checkpoints/distill/best_student_distill.pt `
  --data_file data/score_input_ids.pt `
  --weight_bits 8 `
  --epochs 5 `
  --lr 1e-5 `
  --batch_size 4 `
  --out_dir checkpoints/qat_w8a32

# W4A32 (4-bit weights, 32-bit activations) - Recommended
python src/train/qat_train.py `
  --student_config configs/student_b.json `
  --init_checkpoint checkpoints/distill/best_student_distill.pt `
  --data_file data/score_input_ids.pt `
  --weight_bits 4 `
  --act_bits 32 `
  --epochs 5 `
  --lr 1e-5 `
  --batch_size 4 `
  --out_dir checkpoints/qat_w4a32

# W4A8 (4-bit weights, 8-bit activations)
python src/train/qat_train.py `
  --student_config configs/student_b.json `
  --init_checkpoint checkpoints/distill/best_student_distill.pt `
  --data_file data/score_input_ids.pt `
  --weight_bits 4 `
  --act_bits 8 `
  --quantize_acts `
  --epochs 5 `
  --lr 1e-5 `
  --batch_size 4 `
  --out_dir checkpoints/qat_w4a8

# W8A8 (8-bit weights, 8-bit activations)
python src/train/qat_train.py `
  --student_config configs/student_b.json `
  --init_checkpoint checkpoints/distill/best_student_distill.pt `
  --data_file data/score_input_ids.pt `
  --weight_bits 8 `
  --act_bits 8 `
  --quantize_acts `
  --epochs 5 `
  --lr 1e-5 `
  --batch_size 4 `
  --out_dir checkpoints/qat_w8a8
```

**Outputs**: `checkpoints/qat_*/best_qat_student.pt` (271 MB each)

---

### Phase 4: ONNX Export

Export models to ONNX format with quantization "baked in" to weights.

**File**: `src/export/export_qat_clean.py`

**Commands**:

```powershell
# Export FP32 baseline (for comparison)
python src/export/export_fp32.py `
  --checkpoint checkpoints/distill/best_student_distill.pt `
  --student_config configs/student_b.json `
  --out_path checkpoints/onnx/student_fp32.onnx `
  --seq_len 128

# Export QAT models (clean - quantization folded)

# W8A32 (8-bit weights, 32-bit activations)
python src/export/export_qat_clean.py `
  --checkpoint checkpoints/qat_w8a32/best_qat_student.pt `
  --student_config configs/student_b.json `
  --out_path checkpoints/onnx/student_qat_w8a32_clean.onnx `
  --seq_len 128 `
  --weight_bits 8 `
  --act_bits 32

# W4A32 (4-bit weights, 32-bit activations)
python src/export/export_qat_clean.py `
  --checkpoint checkpoints/qat_w4a32/best_qat_student.pt `
  --student_config configs/student_b.json `
  --out_path checkpoints/onnx/student_qat_w4a32_clean.onnx `
  --seq_len 128 `
  --weight_bits 4 `
  --act_bits 32

# W4A8 (4-bit weights, 8-bit activations)
python src/export/export_qat_clean.py `
  --checkpoint checkpoints/qat_w4a8/best_qat_student.pt `
  --student_config configs/student_b.json `
  --out_path checkpoints/onnx/student_qat_w4a8_clean.onnx `
  --seq_len 128 `
  --weight_bits 4 `
  --act_bits 8

# W8A8 (8-bit weights, 8-bit activations)
python src/export/export_qat_clean.py `
  --checkpoint checkpoints/qat_w8a8/best_qat_student.pt `
  --student_config configs/student_b.json `
  --out_path checkpoints/onnx/student_qat_w8a8_clean.onnx `
  --seq_len 128 `
  --weight_bits 8 `
  --act_bits 8
```

**Outputs**: `checkpoints/onnx/*_clean.onnx` (271 MB each, FP32)

---

### Phase 5: INT8 Quantization

Apply post-export INT8 quantization using ONNX Runtime.

**File**: `scripts/quantize_onnx.py`

**Commands**:

```powershell
python scripts/quantize_onnx.py `
  --model checkpoints/onnx/student_fp32.onnx `
  --output checkpoints/onnx_quantized/student_fp32_int8.onnx

python scripts/quantize_onnx.py `
  --model checkpoints/onnx/student_qat_w8a32_clean.onnx `
  --output checkpoints/onnx_quantized/student_qat_w8a32_clean_int8.onnx

python scripts/quantize_onnx.py `
  --model checkpoints/onnx/student_qat_w4a32_clean.onnx `
  --output checkpoints/onnx_quantized/student_qat_w4a32_clean_int8.onnx

python scripts/quantize_onnx.py `
  --model checkpoints/onnx/student_qat_w4a8_clean.onnx `
  --output checkpoints/onnx_quantized/student_qat_w4a8_clean_int8.onnx

python scripts/quantize_onnx.py `
  --model checkpoints/onnx/student_qat_w8a8_clean.onnx `
  --output checkpoints/onnx_quantized/student_qat_w8a8_clean_int8.onnx
```

**Outputs**: `checkpoints/onnx/*_int8.onnx` (68 MB each, **75% reduction!**)

---

### Phase 6: Evaluation

Evaluate model quality and performance.

#### Generate Test Data

```powershell
python -c "from datasets import load_dataset; from transformers import AutoTokenizer; import torch; from pathlib import Path; tokenizer = AutoTokenizer.from_pretrained('gpt2'); ds = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test'); texts = [x['text'] for x in ds if x['text'].strip()]; enc = tokenizer(texts, truncation=False); all_ids = []; [all_ids.extend(arr) for arr in enc['input_ids']]; seq_len = 128; total_len = (len(all_ids) // seq_len) * seq_len; blocks = [all_ids[i:i+seq_len] for i in range(0, total_len, seq_len)]; Path('data').mkdir(exist_ok=True); torch.save(blocks, 'data/wikitext_test_clean.pt'); print(f'Created {len(blocks)} test sequences')"
```

#### Evaluate Perplexity

**File**: `scripts/eval_onnx_perplexity.py`

```powershell
python scripts/eval_onnx_perplexity.py `
  --model checkpoints/onnx_quantized/student_fp32_int8.onnx `
  --data data/wikitext_test_clean.pt `
  --batch_size 4

python scripts/eval_onnx_perplexity.py `
  --model checkpoints/onnx_quantized/student_qat_w8a32_clean_int8.onnx `
  --data data/wikitext_test_clean.pt `
  --batch_size 4

python scripts/eval_onnx_perplexity.py `
  --model checkpoints/onnx_quantized/student_qat_w4a32_clean_int8.onnx `
  --data data/wikitext_test_clean.pt `
  --batch_size 4

python scripts/eval_onnx_perplexity.py `
  --model checkpoints/onnx_quantized/student_qat_w4a8_clean_int8.onnx `
  --data data/wikitext_test_clean.pt `
  --batch_size 4

python scripts/eval_onnx_perplexity.py `
  --model checkpoints/onnx_quantized/student_qat_w8a8_clean_int8.onnx `
  --data data/wikitext_test_clean.pt `
  --batch_size 4
```

#### Benchmark Performance

**File**: `scripts/benchmark_onnx.py`

```powershell
python scripts/benchmark_onnx.py `
  --model checkpoints/onnx_quantized/student_fp32_int8.onnx `
  --seq_len 128 --batch_size 1 --warmup 10 --steps 100 --device cpu

python scripts/benchmark_onnx.py `
  --model checkpoints/onnx_quantized/student_qat_w8a32_clean_int8.onnx `
  --seq_len 128 --batch_size 1 --warmup 10 --steps 100 --device cpu

python scripts/benchmark_onnx.py `
  --model checkpoints/onnx_quantized/student_qat_w4a32_clean_int8.onnx `
  --seq_len 128 --batch_size 1 --warmup 10 --steps 100 --device cpu

python scripts/benchmark_onnx.py `
  --model checkpoints/onnx_quantized/student_qat_w4a8_clean_int8.onnx `
  --seq_len 128 --batch_size 1 --warmup 10 --steps 100 --device cpu

python scripts/benchmark_onnx.py `
  --model checkpoints/onnx_quantized/student_qat_w8a8_clean_int8.onnx `
  --seq_len 128 --batch_size 1 --warmup 10 --steps 100 --device cpu
```

---

## 🔬 Technical Details

### Knowledge Distillation

- **Teacher**: GPT-2 (124M parameters)
- **Student**: Custom decoder (fewer layers/heads)
- **Loss**: Weighted combination of KL divergence (soft labels) + cross-entropy (hard labels)
- **Temperature**: 2.0 for label smoothing

### Quantization-Aware Training (QAT)

- **Method**: LSQ (Learned Step Size Quantization)
- **Configurations**:
  - W8A32: 8-bit weights, 32-bit activations
  - W4A32: 4-bit weights, 32-bit activations (best results)
  - W4A8: 4-bit weights, 8-bit activations
- **Key Innovation**: Quantization folding into weights during ONNX export

### ONNX Export Strategy

**Problem**: Direct export includes `FakeQuantize` nodes in the graph, preventing proper INT8 quantization.

**Solution**: `export_qat_clean.py` "bakes" quantization into weights:
1. Run one forward pass through quantizers to get quantized weight values
2. Replace `QuantLinear`/`QuantEmbedding` with regular `Linear`/`Embedding` using quantized weights
3. Export clean FP32 ONNX (no quant ops)
4. Apply standard INT8 quantization → 75% size reduction

---

## 📚 Key Files Explained

### Core Training Scripts

- **`src/models/student.py`**: Student model architecture definition
- **`src/train/distill_train.py`**: Knowledge distillation training loop
- **`src/train/qat_train.py`**: Quantization-aware fine-tuning
- **`src/quant/lsq.py`**: LSQ quantization implementation (QuantLinear, QuantEmbedding, FakeQuantize)

### Export & Optimization

- **`src/export/export_qat_clean.py`**: ✅ **Use this** - Exports with quantization folded
- **`src/export/export_onnx.py`**: ❌ Old version - includes quant ops in graph

### Evaluation Scripts

- **`scripts/quantize_onnx.py`**: Post-export INT8 quantization
- **`scripts/eval_onnx_perplexity.py`**: Perplexity evaluation on test set
- **`scripts/benchmark_onnx.py`**: Latency/throughput benchmarks
- **`scripts/make_scoring_data.py`**: Generate calibration/evaluation datasets

---

## 🎓 References

- **Knowledge Distillation**: Hinton et al., "Distilling the Knowledge in a Neural Network" (2015)
- **LSQ Quantization**: Esser et al., "Learned Step Size Quantization" (ICLR 2020)
- **ONNX Runtime**: https://onnxruntime.ai/

---

## 📝 License

MIT License - See LICENSE file for details

---

## 🙏 Acknowledgments

Built using:
- PyTorch
- Transformers (Hugging Face)
- ONNX Runtime
- WikiText-2 dataset

---

## 🐛 Troubleshooting

### CUDA Provider Not Available

If you see warnings about `CUDAExecutionProvider` not available:

```bash
pip uninstall onnxruntime
pip install onnxruntime-gpu
```

Note: Requires CUDA 12.x and cuDNN 9.x installed on your system.

### Memory Issues During Training

Reduce batch size in training commands:
```powershell
--batch_size 4  # or even 2 for very limited memory
```

### Perplexity is Very High

Ensure you're using the test set (`wikitext_test_clean.pt`) and not training data for evaluation.

---

## 🚀 Future Improvements

- [ ] Add support for more quantization schemes (W2A8, mixed precision)
- [ ] Implement dynamic batching for inference
- [ ] Add TensorRT support for NVIDIA GPUs
- [ ] Extend to larger models (GPT-2 Medium/Large)
- [ ] Add pruning techniques (structured/unstructured)

---

**Happy Compressing! 🎉**
