# src/train/qat_train.py
"""
QAT training for Student model using LSQ (Learned Step Size Quantization).

- Loads distilled student checkpoint (full precision)
- Wraps Linear + Embedding with QuantLinear/QuantEmbedding (LSQ)
- Fine-tunes with CE + optional KD from GPT-2 teacher
- Evaluates perplexity on a held-out split

Usage (example):

python src/train/qat_train.py \
  --init_checkpoint checkpoints/distill/best_student_distill.pt \
  --student_config configs/student_b.json \
  --data_file data/score_input_ids.pt \
  --out_dir checkpoints/qat_w4a8 \
  --weight_bits 4 \
  --act_bits 8 \
  --quantize_acts False \
  --use_teacher \
  --epochs 4 \
  --batch_size 16 \
  --lr 5e-5 \
  --device cuda
"""

import argparse
import math
import time
from pathlib import Path
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM

# add repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.models.student import build_student_from_json
from src.quant.lsq import prepare_qat_model

# ---------------- utilities ----------------

def load_checkpoint_state(path):
    ckpt = torch.load(path, map_location="cpu")
    if isinstance(ckpt, dict) and "model_state" in ckpt:
        return ckpt["model_state"], ckpt
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt["state_dict"], ckpt
    else:
        return ckpt, ckpt

def collate_blocks_fn(batch):
    # batch: list of lists or tensors
    first = batch[0]
    if isinstance(first, list):
        return torch.LongTensor(batch)
    if isinstance(first, torch.Tensor):
        try:
            return torch.stack(batch)
        except Exception:
            return torch.LongTensor([b.tolist() for b in batch])
    if isinstance(first, dict) and "input_ids" in first:
        return torch.LongTensor([b["input_ids"] for b in batch])
    raise RuntimeError("Unsupported batch element type in collate.")

def prepare_dataloaders(data_file: str, batch_size: int, val_split: float = 0.01):
    blocks = torch.load(data_file)
    if isinstance(blocks, torch.Tensor):
        blocks = blocks.tolist()
    n = len(blocks)
    if n == 0:
        raise RuntimeError(f"No token blocks in {data_file}")
    n_val = max(1, int(math.ceil(val_split * n)))
    val_blocks = blocks[:n_val]
    train_blocks = blocks[n_val:]
    train_loader = DataLoader(train_blocks, batch_size=batch_size, shuffle=True, collate_fn=collate_blocks_fn)
    val_loader = DataLoader(val_blocks, batch_size=batch_size, shuffle=False, collate_fn=collate_blocks_fn)
    return train_loader, val_loader

def batch_to_device(batch, device):
    if isinstance(batch, torch.Tensor):
        t = batch.long().to(device)
        if t.dim() == 1:
            t = t.unsqueeze(0)
        return t
    if isinstance(batch, list):
        return torch.LongTensor(batch).to(device)
    if isinstance(batch, dict) and "input_ids" in batch:
        return torch.LongTensor(batch["input_ids"]).to(device)
    raise RuntimeError("Unsupported batch type in batch_to_device")

# ---------------- losses ----------------

def kd_kl_loss(teacher_logits, student_logits, temperature: float):
    T = temperature
    t = torch.nn.functional.log_softmax(teacher_logits / T, dim=-1)
    s = torch.nn.functional.log_softmax(student_logits / T, dim=-1)
    p_t = torch.exp(t)
    kl = (p_t * (t - s)).sum(dim=-1).mean()
    return kl * (T * T)

@torch.no_grad()
def evaluate_ppl(model, dataloader, device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0.0
    for batch in dataloader:
        input_ids = batch_to_device(batch, device)
        attn_mask = torch.ones_like(input_ids, device=device)
        out = model(input_ids=input_ids, attention_mask=attn_mask, return_dict=True)
        logits = out["logits"] if isinstance(out, dict) else out[0]
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        loss = torch.nn.functional.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="sum",
        )
        total_loss += float(loss.item())
        total_tokens += float(shift_labels.numel())
    avg_nll = total_loss / total_tokens
    return math.exp(avg_nll)

# ---------------- main training ----------------

def train_qat(args):
    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    print("Device:", device)

    # tokenizer (not heavily used here, but nice to have)
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    train_loader, val_loader = prepare_dataloaders(args.data_file, args.batch_size, val_split=args.val_split)
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    # build student & load distillation checkpoint
    student = build_student_from_json(args.student_config)
    state, raw_ckpt = load_checkpoint_state(args.init_checkpoint)
    try:
        student.load_state_dict(state, strict=True)
        print("Loaded student checkpoint (strict).")
    except Exception as e:
        print("Strict load failed:", e)
        missing, unexpected = student.load_state_dict(state, strict=False)
        print("Missing keys:", missing[:10] if missing else None)
        print("Unexpected keys:", unexpected[:10] if unexpected else None)

    # apply LSQ QAT wrappers
    print(f"Preparing model for QAT: weight_bits={args.weight_bits}, act_bits={args.act_bits}, quantize_acts={args.quantize_acts}")
    _ = prepare_qat_model(
        student,
        weight_bits=args.weight_bits,
        act_bits=args.act_bits,
        quantize_acts=args.quantize_acts,
        calibrate=False,          # can add activation calibration later if needed
        calib_loader=None,
        calib_steps=0,
        device=str(device),
    )

    student.to(device)
    student.train()

    # optional teacher for KD
    teacher = None
    if args.use_teacher:
        teacher = AutoModelForCausalLM.from_pretrained("gpt2")
        teacher.to(device)
        teacher.eval()
        print("Loaded GPT-2 teacher for KD.")

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.0, total_iters=max(1, total_steps))

    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    best_ppl = float("inf")
    global_step = 0

    for epoch in range(args.epochs):
        epoch_loss = 0.0
        start = time.time()
        for step, batch in enumerate(train_loader):
            student.train()
            input_ids = batch_to_device(batch, device)
            attn_mask = torch.ones_like(input_ids, device=device)

            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                s_out = student(input_ids=input_ids, attention_mask=attn_mask, return_dict=True)
                s_logits = s_out["logits"] if isinstance(s_out, dict) else s_out[0]

                shift_logits = s_logits[:, :-1, :].contiguous()
                shift_labels = input_ids[:, 1:].contiguous()

                loss_ce = torch.nn.functional.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                )

                loss = args.alpha * loss_ce

                if teacher is not None:
                    with torch.no_grad():
                        t_out = teacher(input_ids=input_ids, attention_mask=attn_mask, return_dict=True)
                        t_logits = t_out.logits if hasattr(t_out, "logits") else t_out[0]
                    loss_kd = kd_kl_loss(
                        t_logits[:, :-1, :],
                        shift_logits,
                        args.tau,
                    )
                    loss = loss + args.beta * loss_kd

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            scheduler.step()

            epoch_loss += float(loss.item())
            global_step += 1

            if global_step % args.log_steps == 0:
                avg = epoch_loss / (step + 1)
                print(f"[QAT] Epoch {epoch+1}/{args.epochs} step {step+1}/{len(train_loader)} loss {avg:.4f}")

        elapsed = time.time() - start
        avg_loss = epoch_loss / max(1, len(train_loader))
        print(f"[QAT] Epoch {epoch+1} finished in {elapsed:.1f}s avg_loss {avg_loss:.4f}")

        # evaluate PPL
        ppl = evaluate_ppl(student, val_loader, device)
        print(f"[QAT] Validation PPL after epoch {epoch+1}: {ppl:.3f}")

        # save checkpoints
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = out_dir / f"qat_epoch{epoch+1}.pt"
        torch.save({"model_state": student.state_dict(), "ppl": ppl, "epoch": epoch+1}, ckpt_path)
        print("Saved QAT checkpoint to", ckpt_path)

        if ppl < best_ppl:
            best_ppl = ppl
            best_path = out_dir / "best_qat_student.pt"
            torch.save({"model_state": student.state_dict(), "ppl": ppl, "epoch": epoch+1}, best_path)
            print("Saved new best QAT model to", best_path)

    print("[QAT] Training complete. Best PPL:", best_ppl)

# ---------------- CLI ----------------

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--student_config", default="configs/student_b.json")
    p.add_argument("--init_checkpoint", required=True, help="full-precision distilled checkpoint (e.g., best_student_distill.pt)")
    p.add_argument("--data_file", default="data/score_input_ids.pt")
    p.add_argument("--out_dir", default="checkpoints/qat")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--device", type=str, default="cuda")

    p.add_argument("--use_teacher", action="store_true")
    p.add_argument("--tau", type=float, default=2.0)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=2.0)

    p.add_argument("--log_steps", type=int, default=50)
    p.add_argument("--val_split", type=float, default=0.01)

    # QAT-specific
    p.add_argument("--weight_bits", type=int, default=8)
    p.add_argument("--act_bits", type=int, default=8)
    p.add_argument("--quantize_acts", action="store_true")

    args = p.parse_args()
    train_qat(args)
