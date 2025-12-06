"""
distill_train.py

Distillation training script for Student B.
- Loads teacher (gpt2) with hidden states & attentions
- Builds student model (src/models/student.py)
- Implements loss: CE + KD (logits) + hidden MSE (+ optional attention MSE)
- Layer mapping (12 -> 6): [1,3,5,7,9,11]
- Mixed precision with torch.cuda.amp
- Validation perplexity logging and best-checkpoint saving

Place this file at: src/train/distill_train.py
Usage example:
python src/train/distill_train.py --train_dataset wikitext --train_subset 0.01 --out_dir checkpoints/distill \
    --batch_size 16 --seq_len 512 --epochs 4 --lr 2e-4 --tau 2.0 --loss_weights 1.0 2.0 1.0 0.5

"""

import os
import math
import time
import argparse
from pathlib import Path
from typing import List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from tqdm import tqdm

# import student model builder
import sys
from pathlib import Path
# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.models.student import build_student_from_json, load_teacher_for_distillation, StudentConfig


# ---------------- utility functions ----------------

def layer_mapping(teacher_layers: int = 12, student_layers: int = 6) -> List[int]:
    # map student layer i to teacher layer indices (0-based)
    return [round((i + 1) * teacher_layers / (student_layers + 1)) - 1 for i in range(student_layers)]


def compute_perplexity(loss: float) -> float:
    try:
        return math.exp(loss)
    except OverflowError:
        return float('inf')


# ---------------- dataset helpers ----------------

def prepare_dataset(tokenizer, seq_len: int, dataset_name: str = 'openwebtext', subset: float = 0.01):
    # load small subset for quick experiments
    # Handle openwebtext specially - use the Geralt-Targaryen version (Parquet) as Skylion007 is deprecated
    dataset_config = None
    if dataset_name == 'wikitext':
        dataset_config = 'wikitext-103-raw-v1'

    if dataset_config:
        ds = load_dataset(dataset_name, dataset_config, split=f'train[:{int(subset*100)}%]') if subset < 1.0 else load_dataset(dataset_name, dataset_config, split='train')
    else:
        ds = load_dataset(dataset_name, split=f'train[:{int(subset*100)}%]') if subset < 1.0 else load_dataset(dataset_name, split='train')
    # concatenate texts and chunk into blocks
    def tokenize_fn(examples):
        return tokenizer(examples['text'], return_special_tokens_mask=False)

    tokenized = ds.map(lambda x: tokenizer(x['text']), batched=True, remove_columns=ds.column_names)
    # flatten & group into seq_len blocks
    def group_texts(examples):
        # Concatenate all texts.
        concatenated_examples = {k: sum(examples[k], []) for k in examples.keys()}
        total_length = len(concatenated_examples[list(examples.keys())[0]])
        # We drop the small remainder
        if total_length >= seq_len:
            total_length = (total_length // seq_len) * seq_len
        # Split by chunks of max_len.
        result = {
            k: [t[i : i + seq_len] for i in range(0, total_length, seq_len)]
            for k, t in concatenated_examples.items()
        }
        return result

    grouped = tokenized.map(group_texts, batched=True, batch_size=1000)
    return grouped


# ---------------- loss components ----------------

class DistillLoss:
    def __init__(self, tau=2.0, weights=(1.0, 2.0, 1.0, 0.5), device='cuda'):
        # weights: (alpha CE, beta KD, gamma hid, delta att)
        self.tau = tau
        self.alpha, self.beta, self.gamma, self.delta = weights
        self.ce = nn.CrossEntropyLoss()
        self.mse = nn.MSELoss()
        self.device = device

    def logits_kd_loss(self, teacher_logits, student_logits, attention_mask=None):
        # teacher_logits, student_logits: (batch, seq, vocab)
        T = self.tau
        t_logits = teacher_logits / T
        s_logits = student_logits / T
        t_prob = torch.softmax(t_logits, dim=-1)
        s_logprob = torch.log_softmax(s_logits, dim=-1)
        # KL divergence per token, sum over vocab
        kl = torch.sum(t_prob * (torch.log(t_prob + 1e-12) - s_logprob), dim=-1)
        if attention_mask is not None:
            mask = attention_mask.float()
            kl = kl * mask
            denom = mask.sum()
            return (kl.sum() / max(denom, 1.0)) * (T * T)
        else:
            return kl.mean() * (T * T)

    def __call__(self, inputs, teacher_out, student_out):
        # inputs: dict with 'labels' or 'input_ids'
        # teacher_out, student_out: dicts with logits, hidden_states, attentions
        logits_s = student_out['logits']  # (b,seq,vocab)
        logits_t = teacher_out['logits']
        input_ids = inputs['input_ids']
        attention_mask = inputs.get('attention_mask', None)

        # Flatten for CE
        b, seq, vocab = logits_s.size()
        loss_ce = self.ce(logits_s.view(-1, vocab), input_ids.view(-1))

        # KD logits loss (soft targets)
        loss_kd = self.logits_kd_loss(logits_t.detach(), logits_s, attention_mask)

        # hidden-state MSE
        hid_t = teacher_out['hidden_states']  # tuple len=13 (embed + 12)
        hid_s = student_out['hidden_states']  # tuple len=7 (embed + 6)
        # map student layers to teacher layers
        mapping = layer_mapping(len(hid_t) - 1, len(hid_s) - 1)  # exclude embeddings
        loss_hid = 0.0
        for i_s, i_t in enumerate(mapping):
            # student hidden_states: index i_s+1 (skip embedding)
            hs = hid_s[i_s + 1]
            ht = hid_t[i_t + 1]
            # if dims mismatch, user should provide projection in student model
            if hs.shape == ht.shape:
                loss_hid += self.mse(hs, ht.detach())
            else:
                # try projecting student to teacher dim via student.projected_hidden
                projected = student_out.get('projected_hidden', None)
                if projected is not None:
                    loss_hid += self.mse(projected[i_s], ht.detach())
                else:
                    # fallback: interpolate smaller to larger via linear layer not provided -> skip
                    loss_hid += 0.0
        loss_hid = loss_hid / max(1, len(mapping))

        # attention MSE (optional)
        att_t = teacher_out['attentions']
        att_s = student_out['attentions']
        loss_att = 0.0
        try:
            for i_s, i_t in enumerate(mapping):
                a_s = att_s[i_s]
                a_t = att_t[i_t]
                # attentions shapes may differ in head counts; average over heads
                if a_s.shape == a_t.shape:
                    loss_att += self.mse(a_s, a_t.detach())
                else:
                    # pool heads to match dims
                    # average over head dim
                    a_s_avg = a_s.mean(dim=1, keepdim=True)
                    a_t_avg = a_t.mean(dim=1, keepdim=True)
                    loss_att += self.mse(a_s_avg, a_t_avg.detach())
            loss_att = loss_att / max(1, len(mapping))
        except Exception:
            loss_att = 0.0

        total = self.alpha * loss_ce + self.beta * loss_kd + self.gamma * loss_hid + self.delta * loss_att
        return {
            'total': total,
            'ce': loss_ce.item(),
            'kd': loss_kd.item() if isinstance(loss_kd, torch.Tensor) else float(loss_kd),
            'hid': loss_hid.item() if isinstance(loss_hid, torch.Tensor) else float(loss_hid),
            'att': loss_att.item() if isinstance(loss_att, torch.Tensor) else float(loss_att),
        }


# ---------------- training & validation loops ----------------

def evaluate_ppl(model, teacher, dataloader, device, tokenizer, loss_module, max_eval_steps=None):
    model.eval(); teacher.eval()
    total_loss = 0.0
    n_tokens = 0
    start = time.time()
    with torch.no_grad():
        for step, batch in enumerate(dataloader):
            input_ids = torch.tensor(batch['input_ids']).to(device)
            attention_mask = torch.ones_like(input_ids).to(device)
            teacher_out = teacher(input_ids, attention_mask=attention_mask, output_hidden_states=True, output_attentions=True, return_dict=True)
            student_out = model(input_ids, attention_mask=attention_mask, return_dict=True)
            res = loss_module({'input_ids': input_ids, 'attention_mask': attention_mask},
                              {'logits': teacher_out.logits, 'hidden_states': teacher_out.hidden_states, 'attentions': teacher_out.attentions},
                              {'logits': student_out['logits'], 'hidden_states': student_out['hidden_states'], 'attentions': student_out['attentions'], 'projected_hidden': student_out.get('projected_hidden', None)})
            total_loss += res['total'].item() * input_ids.size(0)
            n_tokens += input_ids.size(0)
            if max_eval_steps and step >= max_eval_steps:
                break
    avg_loss = total_loss / max(1, n_tokens)
    ppl = compute_perplexity(avg_loss)
    return avg_loss, ppl, time.time() - start


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() and args.device == 'cuda' else 'cpu')
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token

    # Prepare datasets
    print('Loading dataset...')
    train_ds = prepare_dataset(tokenizer, args.seq_len, dataset_name=args.train_dataset, subset=args.train_subset)
    val_ds = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')
    # group validation similarly
    def val_tokenize(examples):
        return tokenizer(examples['text'])
    tokenized_val = val_ds.map(lambda x: tokenizer(x['text']), batched=True, remove_columns=val_ds.column_names)
    grouped_val = tokenized_val.map(
        lambda ex: {'input_ids': [sum(ex['input_ids'], [])[:args.seq_len]]}, 
        batched=True, 
        remove_columns=tokenized_val.column_names
    )

    # DataLoaders
    train_ds.set_format(type='torch', columns=['input_ids'])
    grouped_val.set_format(type='torch', columns=['input_ids'])
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(grouped_val, batch_size=args.eval_batch_size)

    # Models
    print('Building models...')
    teacher = load_teacher_for_distillation(device)
    student = build_student_from_json(args.student_config, tie_word_embeddings=True, teacher_d_model=teacher.config.n_embd)
    student.to(device)

    print('Student params:', student.param_count())

    # Optimizer & scheduler
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=total_steps)

    loss_module = DistillLoss(tau=args.tau, weights=(args.alpha, args.beta, args.gamma, args.delta), device=device)

    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    best_ppl = float('inf')
    global_step = 0

    for epoch in range(args.epochs):
        student.train()
        epoch_loss = 0.0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        
        for step, batch in enumerate(progress_bar):
            input_ids = batch['input_ids'].to(device)
            attention_mask = torch.ones_like(input_ids).to(device)

            # teacher forward (no grad)
            with torch.no_grad():
                teacher_out = teacher(input_ids, attention_mask=attention_mask, output_hidden_states=True, output_attentions=True, return_dict=True)

            # student forward
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                student_out = student(input_ids, attention_mask=attention_mask, return_dict=True)
                loss_dict = loss_module({'input_ids': input_ids, 'attention_mask': attention_mask},
                                        {'logits': teacher_out.logits, 'hidden_states': teacher_out.hidden_states, 'attentions': teacher_out.attentions},
                                        {'logits': student_out['logits'], 'hidden_states': student_out['hidden_states'], 'attentions': student_out['attentions'], 'projected_hidden': student_out.get('projected_hidden', None)})
                loss = loss_dict['total']

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()

            epoch_loss += loss.item()
            global_step += 1

            progress_bar.set_postfix({'loss': f"{loss.item():.4f}"})

            if global_step % args.log_steps == 0:
                pass
                # print(f"Epoch {epoch+1} step {global_step} loss {loss.item():.4f} (CE {loss_dict['ce']:.4f} KD {loss_dict['kd']:.4f} HID {loss_dict['hid']:.4f})")

        # end epoch -> evaluate
        avg_epoch_loss = epoch_loss / max(1, len(train_loader))
        val_loss, val_ppl, val_time = evaluate_ppl(student, teacher, val_loader, device, tokenizer, loss_module, max_eval_steps=args.max_eval_steps)
        print(f"Epoch {epoch+1} finished. TrainLoss={avg_epoch_loss:.4f}. ValLoss={val_loss:.4f}. ValPPL={val_ppl:.4f}. EvalTime={val_time:.1f}s")

        # save best
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = out_dir / f"student_distill_epoch{epoch+1}.pt"
        student.save_checkpoint(str(ckpt_path), optimizer=optimizer, scheduler=scheduler)

        if val_ppl < best_ppl:
            best_ppl = val_ppl
            student.save_checkpoint(str(out_dir / 'best_student_distill.pt'), optimizer=optimizer, scheduler=scheduler)
            print('Saved new best model with PPL', best_ppl)

    print('Training finished')


# ---------------- CLI ----------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--student_config', type=str, default='configs/student_b.json')
    parser.add_argument('--train_dataset', type=str, default='openwebtext')
    parser.add_argument('--train_subset', type=float, default=0.01)
    parser.add_argument('--out_dir', type=str, default='checkpoints/distill')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--eval_batch_size', type=int, default=8)
    parser.add_argument('--seq_len', type=int, default=512)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--warmup_steps', type=int, default=500)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--tau', type=float, default=2.0)
    parser.add_argument('--alpha', type=float, default=1.0)
    parser.add_argument('--beta', type=float, default=2.0)
    parser.add_argument('--gamma', type=float, default=1.0)
    parser.add_argument('--delta', type=float, default=0.5)
    parser.add_argument('--log_steps', type=int, default=50)
    parser.add_argument('--max_eval_steps', type=int, default=200)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    train(args)
