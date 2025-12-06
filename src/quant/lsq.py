# src/quant/lsq.py
"""
LSQ (Learned Step Size Quantization) QAT helpers.

Implements:
- LSQQuantizeFunction: autograd.Function implementing STE + proper grad scaling for scale param.
- LSQQuantizer: nn.Module wrapper for quantizing tensors given learnable scale.
- QuantLinear: wrapper around nn.Linear that quantizes weight (and optionally activations).
- QuantEmbedding: wrapper around nn.Embedding that quantizes embeddings.
- replace_modules_qat: recursive replacer to swap Linear/Embedding -> Quant* counterparts.
- prepare_qat_model: convenience function to enable QAT on a model and (optionally) init scales.

References:
Esser et al., ICLR 2020 (LSQ)
"""

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
from torch.autograd import Function


# ------------------ Low-level LSQ Function ------------------
class LSQQuantizeFunction(Function):
    """
    Forward:
        y = clamp(round(x / s), qn, qp) * s
    Backward:
        - gradient wrt x: pass-through (STE)
        - gradient wrt s: special scaled gradient per LSQ paper:
            g = sum( (round(x/s) - x/s) * indicator_inside_bounds ) / sqrt(N * qp)
    """
    @staticmethod
    def forward(ctx, x: torch.Tensor, s: torch.Tensor, qn: int, qp: int):
        # x: input tensor
        # s: scalar scale tensor (learnable)
        ctx.save_for_backward(x, s)
        ctx.qn = qn
        ctx.qp = qp

        # quantize
        x_div_s = x / s
        x_rounded = x_div_s.round()
        x_clamped = x_rounded.clamp(qn, qp)
        y = x_clamped * s
        return y

    @staticmethod
    def backward(ctx, grad_output):
        x, s = ctx.saved_tensors
        qn = ctx.qn
        qp = ctx.qp

        # grad w.r.t x: through identity (STE)
        grad_x = grad_output.clone()

        # grad w.r.t s (scale)
        x_div_s = x / s
        x_rounded = x_div_s.round()
        x_clamped = x_rounded.clamp(qn, qp)

        # indicator: 1 when x_div_s in (qn, qp), else 0
        inside = ((x_div_s >= qn) & (x_div_s <= qp)).to(dtype=grad_output.dtype)

        # per-element gradient contribution
        grad_s_per_elem = (x_clamped - x_div_s) * inside

        # sum and scale
        g = (grad_output * grad_s_per_elem).sum()
        # normalize by sqrt(N * qp) per LSQ paper (N = number of elements)
        N = x.numel()
        grad_s = g / math.sqrt(N * qp)

        return grad_x, grad_s, None, None


# ------------------ High-level Quantizer ------------------
class LSQQuantizer(nn.Module):
    """
    Learnable step-size quantizer.
    - n_bits: number of quantization bits
    - signed: whether quantization is signed (weights) or unsigned (activations often unsigned)
    - init_scale: optional scale init
    - is_weight: flag to initialize differently for weights
    """
    def __init__(self, n_bits: int = 8, signed: bool = True, init_scale: Optional[float] = None, is_weight: bool = False):
        super().__init__()
        assert 2 <= n_bits <= 16, "n_bits out of reasonable range"
        self.n_bits = n_bits
        self.signed = signed
        self.is_weight = is_weight
        self.qn, self.qp = self._get_qn_qp(n_bits, signed)
        # scale param
        self.s = nn.Parameter(torch.tensor(1.0))  # will be initialized properly later if possible
        self.register_buffer('_initialized', torch.tensor(0, dtype=torch.uint8))

        if init_scale is not None:
            self.s.data.fill_(float(init_scale))
            self._initialized.fill_(1)

    @staticmethod
    def _get_qn_qp(n_bits: int, signed: bool) -> Tuple[int, int]:
        if signed:
            qn = - (1 << (n_bits - 1))
            qp = (1 << (n_bits - 1)) - 1
        else:
            qn = 0
            qp = (1 << n_bits) - 1
        return qn, qp

    def init_from_tensor(self, x: torch.Tensor):
        """Initialize scale using LSQ heuristic: s = 2 * E|x| / sqrt(qp)"""
        # use mean absolute value heuristic
        mean_abs = x.abs().mean().item()
        scale = 2.0 * mean_abs / math.sqrt(self.qp)
        if scale <= 0 or math.isnan(scale):
            scale = 1.0
        self.s.data.fill_(scale)
        self._initialized.fill_(1)

    def forward(self, x: torch.Tensor):
        if not bool(self._initialized.item()):
            # lazy init from x
            self.init_from_tensor(x.detach())
        # ensure s positive
        s = self.s.abs() + 1e-8
        return LSQQuantizeFunction.apply(x, s, self.qn, self.qp)


# ------------------ Quantized Linear & Embedding wrappers ------------------
class QuantLinear(nn.Module):
    """
    Replacement for nn.Linear that quantizes weights (and optionally activations)
    during forward. Activations can be quantized by passing act_quantizer.
    """
    def __init__(self, linear: nn.Linear, weight_bits: int = 8, act_bits: int = 8,
                 quantize_acts: bool = False, per_channel: bool = False):
        super().__init__()
        # copy original linear weights/bias
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.bias = linear.bias is not None
        self.use_bias = linear.bias is not None

        # store float weight as parameter (we will quantize a view of it)
        self.weight = nn.Parameter(linear.weight.data.clone())
        if self.use_bias:
            self.bias_param = nn.Parameter(linear.bias.data.clone())
        else:
            self.bias_param = None

        # quantizers
        self.weight_q = LSQQuantizer(n_bits=weight_bits, signed=True, is_weight=True)
        self.act_q = LSQQuantizer(n_bits=act_bits, signed=False) if quantize_acts else None
        self.quantize_acts = quantize_acts

    def forward(self, x: torch.Tensor):
        # optionally quantize activations
        if self.quantize_acts and self.act_q is not None:
            x_q = self.act_q(x)
        else:
            x_q = x

        # quantize weight (per-tensor)
        w_q = self.weight_q(self.weight)
        return nn.functional.linear(x_q, w_q, self.bias_param)


class QuantEmbedding(nn.Module):
    """
    Replacement for nn.Embedding that quantizes embedding weights.
    """
    def __init__(self, emb: nn.Embedding, weight_bits: int = 8):
        super().__init__()
        self.num_embeddings = emb.num_embeddings
        self.embedding_dim = emb.embedding_dim
        self.weight = nn.Parameter(emb.weight.data.clone())
        self.weight_q = LSQQuantizer(n_bits=weight_bits, signed=True, is_weight=True)

    def forward(self, x: torch.LongTensor):
        w_q = self.weight_q(self.weight)
        return nn.functional.embedding(x, w_q, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, sparse=False)


# -------------- helpers to replace modules in a model ----------------
def replace_module(parent: nn.Module, child_name: str, new_module: nn.Module):
    """
    Replace parent._modules[child_name] = new_module
    """
    parent._modules[child_name] = new_module


def replace_modules_qat(model: nn.Module, weight_bits: int = 8, act_bits: int = 8,
                        quantize_acts: bool = False, module_types_to_replace: Optional[Tuple[type]] = None):
    """
    Walk model modules and replace Liner/Embedding with QuantLinear/QuantEmbedding.
    Returns list of (module_path, old_module, new_module) replacements for bookkeeping.
    """
    if module_types_to_replace is None:
        module_types_to_replace = (nn.Linear, nn.Embedding)

    replacements = []

    for name, mod in list(model.named_children()):
        # Recursive for children
        replace_modules_qat(mod, weight_bits=weight_bits, act_bits=act_bits, quantize_acts=quantize_acts,
                            module_types_to_replace=module_types_to_replace)

        # replace if exact type match
        if isinstance(mod, nn.Linear) and nn.Linear in module_types_to_replace:
            new_mod = QuantLinear(mod, weight_bits=weight_bits, act_bits=act_bits, quantize_acts=quantize_acts)
            replace_module(model, name, new_mod)
            replacements.append((name, mod, new_mod))
        elif isinstance(mod, nn.Embedding) and nn.Embedding in module_types_to_replace:
            new_mod = QuantEmbedding(mod, weight_bits=weight_bits)
            replace_module(model, name, new_mod)
            replacements.append((name, mod, new_mod))

    return replacements


# ------------- convenience: prepare model for QAT -----------------
def prepare_qat_model(model: nn.Module, weight_bits: int = 8, act_bits: int = 8, quantize_acts: bool = False,
                      calibrate: bool = True, calib_loader: Optional[torch.utils.data.DataLoader] = None, calib_steps: int = 10, device: str = 'cuda'):
    """
    Replace modules with quant wrappers and optionally run a short calibration
    pass to initialize scale parameters from activations.

    - quantize_acts: whether to quantize activations too (costly but gives full QAT)
    - calibrate: if True and calib_loader provided, run a few forward passes to init activation scales
    """
    # replace modules
    replacements = replace_modules_qat(model, weight_bits=weight_bits, act_bits=act_bits, quantize_acts=quantize_acts)

    # Collect all LSQQuantizer modules to init from weight tensors if not already initialized
    def collect_quantizers(m: nn.Module):
        qs = []
        for child in m.modules():
            if isinstance(child, LSQQuantizer):
                qs.append(child)
        return qs

    all_qs = collect_quantizers(model)
    # initialize weight quantizer scales from their weight tensors
    for name, mod, new_mod in replacements:
        if isinstance(new_mod, QuantLinear):
            # init weight quantizer
            new_mod.weight_q.init_from_tensor(new_mod.weight.data)
        elif isinstance(new_mod, QuantEmbedding):
            new_mod.weight_q.init_from_tensor(new_mod.weight.data)

    # optional calibration: run some batches to init activation quantizers
    if calibrate and quantize_acts and calib_loader is not None:
        model.eval()
        device = torch.device(device)
        with torch.no_grad():
            steps = 0
            for batch in calib_loader:
                # assume batch dict contains 'input_ids' like your dataset pipeline
                if 'input_ids' not in batch:
                    continue
                input_ids = batch['input_ids'].to(device)
                # forward (model should accept input_ids)
                model(input_ids)
                steps += 1
                if steps >= calib_steps:
                    break
        model.train()

    return replacements
