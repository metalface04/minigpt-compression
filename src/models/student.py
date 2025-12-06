"""
student.py

A clean, production-ready implementation of Student B (6-layer, d_model=512, 8 heads)
for a causal-transformer (GPT-2 style) student model.

Features:
- Builds a HuggingFace-compatible GPT2Config with reduced dimensions
- Optional weight tying (lm_head <-> token embeddings)
- Returns logits, hidden_states, attentions in a friendly dict
- Utilities: count parameters, save/load checkpoints
- Small per-layer projection modules to map student hidden states -> teacher hidden dim
  (useful for hidden-state distillation when teacher and student d_model differ)

Place this file at: src/models/student.py
"""

import json
from typing import Optional, Dict, Any, List

import torch
import torch.nn as nn
from transformers import GPT2Config, GPT2Model, AutoTokenizer


class StudentConfig:
    def __init__(self,
                 n_layers: int = 6,
                 d_model: int = 512,
                 n_heads: int = 8,
                 d_ff: int = 2048,
                 vocab_size: int = 50257,
                 max_positions: int = 1024,
                 dropout: float = 0.1):
        self.n_layers = n_layers
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.vocab_size = vocab_size
        self.max_positions = max_positions
        self.dropout = dropout

    @classmethod
    def from_json(cls, path: str):
        with open(path, 'r') as f:
            j = json.load(f)
        return cls(
            n_layers=j.get('n_layers', 6),
            d_model=j.get('d_model', 512),
            n_heads=j.get('n_heads', 8),
            d_ff=j.get('d_ff', 2048),
            vocab_size=j.get('vocab_size', 50257),
            max_positions=j.get('max_position_embeddings', 1024),
            dropout=j.get('dropout', 0.1)
        )


class StudentModel(nn.Module):
    def __init__(self, cfg: StudentConfig, tie_word_embeddings: bool = True, teacher_d_model: Optional[int] = None):
        """
        cfg: StudentConfig instance
        tie_word_embeddings: if True, tie lm_head weights to token embedding matrix
        teacher_d_model: if provided, create per-layer linear projections that map
                         student hidden states (d_model) -> teacher hidden dim. Useful
                         for hidden-state distillation when teacher and student dims differ.
        """
        super().__init__()
        self.cfg = cfg

        hf_cfg = GPT2Config(
            n_layer=cfg.n_layers,
            n_embd=cfg.d_model,
            n_head=cfg.n_heads,
            n_inner=cfg.d_ff,
            vocab_size=cfg.vocab_size,
            n_positions=cfg.max_positions,
            resid_pdrop=cfg.dropout,
            embd_pdrop=cfg.dropout,
            attn_pdrop=cfg.dropout,
            output_attentions=True,  # Enable output_attentions by default in config
            output_hidden_states=True, # Enable output_hidden_states by default in config
        )

        # Transformer (decoder-only) stack
        self.transformer = GPT2Model(hf_cfg)

        # LM head (linear projection from hidden states to logits)
        # We create an explicit lm_head so we can optionally tie weights
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        if tie_word_embeddings:
            try:
                # tie lm_head weight to token embedding weight
                self.lm_head.weight = self.transformer.wte.weight
            except Exception:
                # if it fails for any reason, ignore. It's not critical.
                pass

        # Optional projection layers: student d_model -> teacher d_model for per-layer hidden loss
        self.teacher_d_model = teacher_d_model
        if teacher_d_model is not None:
            # Create a small Linear for each student layer that maps student->teacher dims
            self.hidden_projections = nn.ModuleList([
                nn.Linear(cfg.d_model, teacher_d_model) for _ in range(cfg.n_layers)
            ])
        else:
            self.hidden_projections = None

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
            return_dict: bool = True) -> Dict[str, Any]:
        """
        Forward pass.
        Returns dict with keys: logits, hidden_states (tuple) if available, attentions (tuple) if available,
        and projected_hidden (list) only if teacher_d_model was provided AND hidden_states were returned.
        """
        # Request attentions and hidden states explicitly
        out = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True,
            output_hidden_states=True,
            return_dict=True,
        )

        last_hidden = out.last_hidden_state  # (batch, seq_len, d_model)
        logits = self.lm_head(last_hidden)

        # If hidden_projections exist and transformer returned hidden_states, compute projections.
        projected_hidden: Optional[List[torch.Tensor]] = None
        if self.hidden_projections is not None and out.hidden_states is not None:
            # out.hidden_states is a tuple: (embedding_output, layer1_out, ..., layerN_out)
            # We want the per-layer (exclude embedding at index 0) corresponding to student layers
            student_layer_hiddens = out.hidden_states[1: 1 + self.cfg.n_layers]
            # Defensive: ensure lengths match
            n_proj = min(len(self.hidden_projections), len(student_layer_hiddens))
            projected_hidden = [proj(h) for proj, h in zip(self.hidden_projections[:n_proj],
                                                           student_layer_hiddens[:n_proj])]

        if return_dict:
            return {
                'logits': logits,
                'hidden_states': out.hidden_states,
                'attentions': out.attentions,
                'projected_hidden': projected_hidden,
            }
        else:
            return logits, out.hidden_states, out.attentions


    # ---------------------- utilities ----------------------
    def save_checkpoint(self, path: str, optimizer: Optional[torch.optim.Optimizer] = None, scheduler: Optional[Any] = None):
        state = {
            'model_state': self.state_dict(),
        }
        if optimizer is not None:
            state['optimizer_state'] = optimizer.state_dict()
        if scheduler is not None:
            try:
                state['scheduler_state'] = scheduler.state_dict()
            except Exception:
                pass
        torch.save(state, path)

    def load_checkpoint(self, path: str, map_location: Optional[str] = None):
        ckpt = torch.load(path, map_location=map_location)
        self.load_state_dict(ckpt['model_state'])
        return ckpt

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------- helper functions ----------------------
def build_student_from_json(json_path: str, tie_word_embeddings: bool = True, teacher_d_model: Optional[int] = None) -> StudentModel:
    cfg = StudentConfig.from_json(json_path)
    return StudentModel(cfg, tie_word_embeddings=tie_word_embeddings, teacher_d_model=teacher_d_model)


def load_teacher_for_distillation(device: str = 'cuda'):
    """Load GPT-2 small teacher with hidden states and attentions enabled."""
    from transformers import AutoModelForCausalLM, GPT2Config

    # 1. Load the config explicitely
    config = GPT2Config.from_pretrained('gpt2')
    
    # 2. FORCE Eager attention
    # This disables the fast SDPA kernel (which hides attentions) 
    # and forces the standard PyTorch implementation (which returns them).
    config.attn_implementation = 'eager' 
    
    # 3. Load the model with this forced config
    teacher = AutoModelForCausalLM.from_pretrained('gpt2', config=config)
    
    teacher.eval()
    teacher.to(device)
    return teacher

# ---------------------- simple smoke test (if run as script) ----------------------
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--json', type=str, default=None, help='optional student config json')
    args = parser.parse_args()

    if args.json:
        model = build_student_from_json(args.json)
    else:
        cfg = StudentConfig()
        model = StudentModel(cfg)

    device = torch.device(args.device)
    model.to(device)

    tokenizer = AutoTokenizer.from_pretrained('gpt2')
    sample = "The quick brown fox jumped over the lazy"
    tokens = tokenizer(sample, return_tensors='pt')['input_ids'].to(device)

    model.eval()
    with torch.no_grad():
        out = model(tokens, return_dict=True)

    print('logits shape:', out['logits'].shape)
    print('num hidden states (including embeddings):', len(out['hidden_states']))
    print('num attentions:', len(out['attentions']))
    if out.get('projected_hidden') is not None:
        print('projected_hidden shapes:', [h.shape for h in out['projected_hidden']])
