# scripts/make_scoring_data.py
import torch
from datasets import load_dataset
from transformers import AutoTokenizer
import argparse
from pathlib import Path

def group_to_blocks(tokenizer, texts, seq_len):
    # Tokenize and block
    enc = tokenizer(texts, truncation=False)
    all_ids = []
    for arr in enc['input_ids']:
        all_ids.extend(arr)
    total_len = (len(all_ids) // seq_len) * seq_len
    blocks = [all_ids[i:i+seq_len] for i in range(0, total_len, seq_len)]
    return blocks

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', type=str, default='wikitext')   # or a file path
    p.add_argument('--subset', type=float, default=0.02)
    p.add_argument('--seq_len', type=int, default=512)
    p.add_argument('--out', type=str, default='data/score_input_ids.pt')
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained('gpt2')
    # small subset -> wikitext fallback
    try:
        if args.dataset.endswith('.txt') and Path(args.dataset).exists():
            # load local text file
            with open(args.dataset, 'r', encoding='utf-8') as f:
                txt = f.read().splitlines()
            texts = txt[:2000]
        else:
            pct = max(1, int(args.subset*100))  # Ensure at least 1%
            ds = load_dataset(args.dataset, 'wikitext-2-raw-v1', split=f'train[:{pct}%]') \
                 if args.dataset == 'wikitext' else load_dataset(args.dataset, split=f'train[:{pct}%]')
            texts = [x['text'] for x in ds if 'text' in x and x['text'] is not None][:2000]
    except Exception:
        # fallback: small wikitext sample
        pct = max(1, int(args.subset*100))  # Ensure at least 1%
        ds = load_dataset('wikitext', 'wikitext-2-raw-v1', split=f'train[:{pct}%]')
        texts = [x['text'] for x in ds][:2000]

    blocks = group_to_blocks(tokenizer, texts, args.seq_len)
    print(f'Prepared {len(blocks)} blocks of length {args.seq_len}. Saving to {args.out}')
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    # Save as tensor list or 2D tensor
    torch.save(blocks, args.out)

if __name__ == '__main__':
    main()
