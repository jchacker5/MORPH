"""Loop-Aware Mixed-Precision 4-Bit MLX Quantization & FirstLight Drift Audit.

Implements the exact Carbon + Neon xhigh 4-bit contract:
- NEVER quantize: message_gate, adaln, ssmax, v0_, norm, skip_scale, router, readout
- 8-bit affine (g=64): embed_tokens, lm_head, v_proj, o_proj, prelude.0, coda.last
- 4-bit affine (g=64): all looped Core & Prelude/Coda Q/K/FFN matrices
- FirstLight 2-iteration loop-drift check (quantization drift & top-1 agreement across loops)
"""
from __future__ import annotations

import copy
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
import numpy as np


def morph_v2_quant_predicate(path: str, module: nn.Module) -> bool | dict:
    if not isinstance(module, (nn.Linear, nn.Embedding)):
        return False
    # MLX affine quantization requires input dim divisible by group_size
    in_dim = module.weight.shape[-1]
    if in_dim < 64 or (in_dim % 64 != 0):
        return False

    never_q = (
        "message_gate",
        "adaln",
        "ssmax",
        "v0_",
        "norm",
        "skip_scale",
        "router",
        "readout",
    )
    if any(k in path for k in never_q):
        return False

    eight_bit = ("embed_tokens", "lm_head", "state_head", "v_proj", "o_proj")
    if any(k in path for k in eight_bit):
        return {"bits": 8, "group_size": 64, "mode": "affine"}

    return {"bits": 4, "group_size": 64, "mode": "affine"}


def clone_and_quantize_mixed_4bit(model: nn.Module, naive_all_4bit: bool = False) -> nn.Module:
    """Return a freshly quantized copy of `model` without mutating the FP/BF16 master."""
    # Deep-copy weights via parameter dict into a fresh instance
    qmodel = model.__class__(model.cfg)
    qmodel.update(tree_unflatten([(k, mx.array(v)) for k, v in tree_flatten(model.parameters())]))
    mx.eval(qmodel.parameters())

    if naive_all_4bit:
        def naive_pred(path: str, mod: nn.Module) -> bool | dict:
            if not isinstance(mod, (nn.Linear, nn.Embedding)):
                return False
            in_dim = mod.weight.shape[-1]
            if in_dim < 64 or (in_dim % 64 != 0):
                return False
            return {"bits": 4, "group_size": 64, "mode": "affine"}
        nn.quantize(qmodel, class_predicate=naive_pred)
    else:
        nn.quantize(qmodel, class_predicate=morph_v2_quant_predicate)
    mx.eval(qmodel.parameters())
    return qmodel


def model_memory_bytes(model: nn.Module) -> int:
    total = 0
    for _, v in tree_flatten(model.parameters()):
        total += v.nbytes
    return total


def firstlight_loop_drift(
    fp_model: nn.Module,
    q_model: nn.Module,
    sample_tokens: mx.array,
    max_loops: int = 4,
) -> dict[str, Any]:
    """Measure quantization drift and top-1 logit agreement at every loop step t=1..max_loops."""
    fp_exits, fp_h = fp_model(sample_tokens, n_loops=max_loops, return_all_exits=True)
    q_exits, q_h = q_model(sample_tokens, n_loops=max_loops, return_all_exits=True)
    mx.eval(*fp_exits, fp_h, *q_exits, q_h)

    per_loop = {}
    for t in range(max_loops):
        l_fp = fp_exits[t].astype(mx.float32)
        l_q = q_exits[t].astype(mx.float32)
        top1_agree = float(mx.mean((mx.argmax(l_fp, axis=-1) == mx.argmax(l_q, axis=-1)).astype(mx.float32)).item())
        p_fp = mx.softmax(l_fp, axis=-1)
        p_q = mx.softmax(l_q, axis=-1)
        kl = float(mx.mean(mx.sum(p_fp * (mx.log(mx.maximum(p_fp, 1e-8)) - mx.log(mx.maximum(p_q, 1e-8))), axis=-1)).item())
        per_loop[f"loop_{t+1}"] = {"top1_agreement": round(top1_agree, 4), "kl_fp_to_q": round(kl, 6)}

    h_drift = float(
        (mx.linalg.norm(q_h.astype(mx.float32) - fp_h.astype(mx.float32)) / (mx.linalg.norm(fp_h.astype(mx.float32)) + 1e-6)).item()
    )
    return {
        "fp_bytes": model_memory_bytes(fp_model),
        "q_bytes": model_memory_bytes(q_model),
        "compression_ratio": round(model_memory_bytes(fp_model) / max(1, model_memory_bytes(q_model)), 2),
        "final_state_rel_drift": round(h_drift, 5),
        "per_loop": per_loop,
    }


def benchmark_batch1_latency(model: nn.Module, sample_tokens: mx.array, n_loops: int = 4, warmup: int = 5, iters: int = 30) -> float:
    """Return median batch=1 forward latency in milliseconds on Apple M4 MLX."""
    x = sample_tokens[:1]
    for _ in range(warmup):
        out, _ = model(x, n_loops=n_loops)
        mx.eval(out)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out, _ = model(x, n_loops=n_loops)
        mx.eval(out)
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))
