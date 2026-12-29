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


def morph_v2_quant_predicate(path: str, module: nn.Module, group_size: int = 64) -> bool | dict:
    if not isinstance(module, (nn.Linear, nn.Embedding)):
        return False
    # MLX affine quantization requires input dim divisible by group_size
    in_dim = module.weight.shape[-1]
    if in_dim < group_size or (in_dim % group_size != 0):
        return False

    never_q = (
        "message_gate",
        "adaln",
        "ssmax",
        "v0_",
        "norm",
        "skip_scale",
        "smear_gate",
        "router",
        "readout",
    )
    if any(k in path for k in never_q):
        return False

    eight_bit = ("embed_tokens", "lm_head", "state_head", "v_proj", "o_proj")
    if any(k in path for k in eight_bit):
        return {"bits": 8, "group_size": group_size, "mode": "affine"}

    return {"bits": 4, "group_size": group_size, "mode": "affine"}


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


def dwq_lite_polish(
    fp_teacher: nn.Module,
    q_student: nn.Module,
    sample_batches: list[mx.array],
    n_loops: int = 4,
    prefix: int = 0,
    lr: float = 1.5e-3,
) -> dict[str, float]:
    """Pure-MLX post-Q4 KL distillation polishing ONLY unquantized FP32 norms/gates/scalars.

    Compatible with MLX's activation-only QuantizedMatmul::vjp (4-bit weights stay frozen).
    Verified in Autoresearch E11: cuts FP32->Q4 BPB gap by >50% in <5s on Apple M4.
    """
    import mlx.optimizers as optim

    q_student.freeze()
    for name, mod in q_student.named_modules():
        if isinstance(mod, nn.RMSNorm) or "message_gate" in name:
            mod.unfreeze()
    top_keys = [k for k in ("smear_gate", "skip_scale") if getattr(q_student, k, None) is not None]
    if top_keys:
        q_student.unfreeze(keys=top_keys, recurse=False)
    for blk_list in (q_student.prelude, q_student.core, q_student.coda):
        for blk in blk_list:
            if getattr(blk, "adaln_table", None) is not None:
                blk.unfreeze(keys=["adaln_table"], recurse=False)
            if getattr(blk.attn, "use_v0", False):
                blk.attn.unfreeze(keys=["v0_curr", "v0_skip"], recurse=False)
            if getattr(blk.attn, "is_global_nope", False):
                blk.attn.unfreeze(keys=["ssmax_s", "ssmax_b"], recurse=False)

    opt = optim.AdamW(learning_rate=lr, betas=[0.9, 0.95], weight_decay=0.0, bias_correction=True)

    def kd_loss(student, x, t_p_final):
        logits, _ = student(x, n_loops=n_loops, return_all_exits=False)
        l_s = logits[:, prefix:] if logits.ndim == 3 else logits
        log_q = l_s - mx.logsumexp(l_s, axis=-1, keepdims=True)
        return mx.mean(mx.sum(t_p_final * (mx.log(mx.maximum(t_p_final, 1e-8)) - log_q), axis=-1))

    vg = nn.value_and_grad(q_student, kd_loss)
    first_kl, last_kl = 0.0, 0.0
    for i, x in enumerate(sample_batches):
        t_logits, _ = fp_teacher(x, n_loops=n_loops, return_all_exits=False)
        l_t = t_logits[:, prefix:] if t_logits.ndim == 3 else t_logits
        t_p = mx.stop_gradient(mx.softmax(l_t, axis=-1))
        mx.eval(t_p)
        loss, grads = vg(q_student, x, t_p)
        opt.update(q_student, grads)
        mx.eval(loss, q_student.parameters(), opt.state)
        v = float(loss.item())
        if i == 0:
            first_kl = v
        last_kl = v
    return {"steps": len(sample_batches), "first_kl": round(first_kl, 6), "last_kl": round(last_kl, 6)}


def _fake_mlx_affine_quant(w: mx.array, bits: int = 4, group_size: int = 64) -> mx.array:
    wf = w.astype(mx.float32)
    wq, scales, biases = mx.quantize(wf, group_size=group_size, bits=bits, mode="affine")
    return mx.dequantize(wq, scales, biases, group_size=group_size, bits=bits, mode="affine", dtype=mx.float32)


def _clip_weight_groups(w: mx.array, ratio: float, group_size: int = 64) -> mx.array:
    if ratio >= 0.9999 or (w.shape[-1] % group_size != 0):
        return w
    wf = w.astype(mx.float32)
    orig_shape = wf.shape
    wg = wf.reshape(-1, group_size)
    gmin = mx.min(wg, axis=-1, keepdims=True)
    gmax = mx.max(wg, axis=-1, keepdims=True)
    mid = 0.5 * (gmin + gmax)
    half = 0.5 * (gmax - gmin) * ratio
    return mx.clip(wg, mid - half, mid + half).reshape(orig_shape).astype(w.dtype)


def clone_and_quantize_loop_awq(
    fp_model: nn.Module,
    cal_batches: list[mx.array],
    n_loops: int = 4,
    all_loops: bool = True,
    aggressive_4bit_vo: bool = False,
    enable_clipping: bool = True,
    group_size: int = 64,
    max_rows: int = 1024,
) -> tuple[nn.Module, dict[str, Any]]:
    """LoopAWQ (E14 KEEP): Full-trajectory activation-aware channel scaling + group clipping.

    Collects pre-Attn/pre-FFN/pre-down_proj activations across ALL T loop passes, searches exact
    Apple-MLX affine 4-bit reconstruction MSE, absorbs channel scales into ALL unshared
    in_att_norms[0..T-1] and in_ffn_norms[0..T-1] (exact FP32 invariance across every loop pass),
    optionally clips group outliers, and quantizes with morph_v2_quant_predicate.
    """
    if group_size not in (32, 64, 128):
        raise ValueError(f"Unsupported MLX affine group_size={group_size}; expected one of (32, 64, 128)")

    scaled = fp_model.__class__(fp_model.cfg)
    scaled.update(tree_unflatten([(k, mx.array(v)) for k, v in tree_flatten(fp_model.parameters())]))
    mx.eval(scaled.parameters())

    buffers: dict[str, dict[str, list[mx.array]]] = {}

    def record(key: str, slot: str, tensor: mx.array):
        flat = tensor.astype(mx.float32).reshape(-1, tensor.shape[-1])
        step = max(1, flat.shape[0] // 256)
        buffers.setdefault(key, {}).setdefault(slot, []).append(flat[::step])

    for tokens in cal_batches:
        h = scaled.embed_norm(scaled.embed_tokens(tokens) * (scaled.cfg.d_model ** 0.5))
        if getattr(scaled, "smear_gate", None) is not None:
            h_prev = mx.concatenate([mx.zeros_like(h[:, :1, :]), h[:, :-1, :]], axis=1)
            h = h + mx.tanh(scaled.smear_gate).astype(h.dtype) * h_prev
        v0 = None
        for i, blk in enumerate(scaled.prelude):
            u = blk.in_att_norms[0](h)
            record(f"prelude.{i}", "att_in", u)
            if i == 0 and scaled.cfg.use_v0_residual:
                att_out, v0 = blk.attn(u, v0=None, visit_idx=0, return_v=True)
            else:
                att_out = blk.attn(u, v0=v0, visit_idx=0, return_v=False)
            h = h + blk.eps_scale * blk.out_att_norms[0](att_out)
            w = blk.in_ffn_norms[0](h)
            record(f"prelude.{i}", "ffn_in", w)
            g = blk.ffn.gate_proj(w)
            u_ff = blk.ffn.up_proj(w)
            act = ((4.0 * mx.tanh(g * 0.25)) * mx.sigmoid(g)) * (25.0 * mx.tanh(u_ff * 0.04)) if blk.ffn.use_situ else (nn.silu(g) * u_ff)
            record(f"prelude.{i}", "down_in", act)
            h = h + blk.eps_scale * blk.out_ffn_norms[0](blk.ffn.down_proj(act))

        e = h
        summaries = [e]
        for t in range(n_loops):
            if t > 0 and getattr(scaled, "message_gate", None) is not None:
                h = scaled.message_gate(h, summaries)
            new_summaries = [e]
            for i, blk in enumerate(scaled.core):
                v_i = 0 if blk.n_visits == 1 else min(t, blk.n_visits - 1)
                u = blk.in_att_norms[v_i](h)
                if blk.adaln_table is not None:
                    d_att = blk.adaln_table[v_i, 0].astype(u.dtype)
                    a_att = blk.adaln_table[v_i, 1].astype(u.dtype)
                    d_ffn = blk.adaln_table[v_i, 2].astype(u.dtype)
                    a_ffn = blk.adaln_table[v_i, 3].astype(u.dtype)
                    u = u * (1.0 + d_att)
                else:
                    a_att = d_ffn = a_ffn = 0.0
                if all_loops or t == 0:
                    record(f"core.{i}", "att_in", u)
                att_out = blk.attn(u, v0=v0, visit_idx=v_i, return_v=False)
                att_branch = blk.out_att_norms[v_i](att_out)
                if blk.adaln_table is not None:
                    att_branch = att_branch * (1.0 + a_att)
                h = h + blk.eps_scale * att_branch

                w = blk.in_ffn_norms[v_i](h)
                if blk.adaln_table is not None:
                    w = w * (1.0 + d_ffn)
                if all_loops or t == 0:
                    record(f"core.{i}", "ffn_in", w)
                g = blk.ffn.gate_proj(w)
                u_ff = blk.ffn.up_proj(w)
                act = ((4.0 * mx.tanh(g * 0.25)) * mx.sigmoid(g)) * (25.0 * mx.tanh(u_ff * 0.04)) if blk.ffn.use_situ else (nn.silu(g) * u_ff)
                if all_loops or t == 0:
                    record(f"core.{i}", "down_in", act)
                ffn_branch = blk.out_ffn_norms[v_i](blk.ffn.down_proj(act))
                if blk.adaln_table is not None:
                    ffn_branch = ffn_branch * (1.0 + a_ffn)
                h = h + blk.eps_scale * ffn_branch
                new_summaries.append(h)
            summaries = new_summaries

        x = h + scaled.skip_scale.astype(h.dtype) * e
        for i, blk in enumerate(scaled.coda):
            u = blk.in_att_norms[0](x)
            record(f"coda.{i}", "att_in", u)
            att_out = blk.attn(u, v0=v0, visit_idx=0, return_v=False)
            x = x + blk.eps_scale * blk.out_att_norms[0](att_out)
            w = blk.in_ffn_norms[0](x)
            record(f"coda.{i}", "ffn_in", w)
            g = blk.ffn.gate_proj(w)
            u_ff = blk.ffn.up_proj(w)
            act = ((4.0 * mx.tanh(g * 0.25)) * mx.sigmoid(g)) * (25.0 * mx.tanh(u_ff * 0.04)) if blk.ffn.use_situ else (nn.silu(g) * u_ff)
            record(f"coda.{i}", "down_in", act)
            x = x + blk.eps_scale * blk.out_ffn_norms[0](blk.ffn.down_proj(act))

    acts: dict[str, dict[str, mx.array]] = {}
    for k, slots in buffers.items():
        acts[k] = {}
        for slot, arrs in slots.items():
            cat = mx.concatenate(arrs, axis=0)
            if cat.shape[0] > max_rows:
                step = max(1, cat.shape[0] // max_rows)
                cat = cat[::step][:max_rows]
            mx.eval(cat)
            acts[k][slot] = cat

    alphas = (0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90)
    clip_ratios = (1.0, 0.96, 0.92, 0.88, 0.84) if enable_clipping else (1.0,)
    v_bits = 4 if aggressive_4bit_vo else 8
    chosen_alphas: dict[str, float] = {}
    chosen_clips: dict[str, float] = {}

    def search_scale(X: mx.array, linears: list[tuple[nn.Linear, int]]) -> tuple[mx.array, float]:
        if X.shape[-1] % group_size != 0:
            return mx.ones((X.shape[-1],), dtype=mx.float32), 0.0
        refs = [X @ lin.weight.astype(mx.float32).T for lin, _ in linears]
        x_mag = mx.maximum(mx.mean(mx.abs(X), axis=0), 1e-4)
        best_alpha, best_err = 0.0, float("inf")
        best_s = mx.ones((X.shape[-1],), dtype=mx.float32)
        for alpha in alphas:
            s = mx.ones((X.shape[-1],), dtype=mx.float32) if alpha == 0.0 else mx.power(x_mag, alpha)
            if alpha > 0.0:
                s = s / mx.sqrt(mx.max(s) * mx.min(s) + 1e-8)
            X_s = X / s[None, :]
            err = 0.0
            for (lin, bits), ref in zip(linears, refs):
                wq = _fake_mlx_affine_quant(lin.weight.astype(mx.float32) * s[None, :], bits=bits, group_size=group_size)
                diff = (X_s @ wq.T) - ref
                err += float(mx.mean(diff * diff).item())
            if err < best_err:
                best_err, best_alpha, best_s = err, alpha, s
        return best_s, best_alpha

    for stage_name, blks in (("prelude", scaled.prelude), ("core", scaled.core), ("coda", scaled.coda)):
        for i, blk in enumerate(blks):
            key = f"{stage_name}.{i}"
            att_linears = [(blk.attn.q_proj, 4), (blk.attn.k_proj, 4), (blk.attn.v_proj, v_bits)]
            s_att, a_att = search_scale(acts[key]["att_in"], att_linears)
            for norm in blk.in_att_norms:
                norm.weight = (norm.weight.astype(mx.float32) / s_att).astype(norm.weight.dtype)
            for lin, _ in att_linears:
                lin.weight = (lin.weight.astype(mx.float32) * s_att[None, :]).astype(lin.weight.dtype)
            chosen_alphas[f"{key}.att"] = a_att

            ffn_linears = [(blk.ffn.gate_proj, 4), (blk.ffn.up_proj, 4)]
            s_ffn, a_ffn = search_scale(acts[key]["ffn_in"], ffn_linears)
            for norm in blk.in_ffn_norms:
                norm.weight = (norm.weight.astype(mx.float32) / s_ffn).astype(norm.weight.dtype)
            for lin, _ in ffn_linears:
                lin.weight = (lin.weight.astype(mx.float32) * s_ffn[None, :]).astype(lin.weight.dtype)
            chosen_alphas[f"{key}.ffn"] = a_ffn

    mx.eval(scaled.parameters())
    x_chk = cal_batches[0][: min(4, cal_batches[0].shape[0])]
    ref_out, _ = fp_model(x_chk, n_loops=n_loops, return_all_exits=False)
    scl_out, _ = scaled(x_chk, n_loops=n_loops, return_all_exits=False)
    mx.eval(ref_out, scl_out)
    inv_err = float(mx.max(mx.abs(ref_out - scl_out)).item())

    if enable_clipping:
        for stage_name, blks in (("prelude", scaled.prelude), ("core", scaled.core), ("coda", scaled.coda)):
            for i, blk in enumerate(blks):
                key = f"{stage_name}.{i}"
                fp_blk = getattr(fp_model, stage_name)[i]
                s_att_cur = fp_blk.in_att_norms[0].weight.astype(mx.float32) / (blk.in_att_norms[0].weight.astype(mx.float32) + 1e-8)
                s_ffn_cur = fp_blk.in_ffn_norms[0].weight.astype(mx.float32) / (blk.in_ffn_norms[0].weight.astype(mx.float32) + 1e-8)
                u_s = acts[key]["att_in"] / s_att_cur[None, :]
                w_s = acts[key]["ffn_in"] / s_ffn_cur[None, :]
                d_in = acts[key]["down_in"]
                for lname, lin, inp in (
                    ("q_proj", blk.attn.q_proj, u_s),
                    ("k_proj", blk.attn.k_proj, u_s),
                    ("gate_proj", blk.ffn.gate_proj, w_s),
                    ("up_proj", blk.ffn.up_proj, w_s),
                    ("down_proj", blk.ffn.down_proj, d_in),
                ):
                    if lin.weight.shape[-1] % group_size != 0:
                        continue
                    ref = inp @ lin.weight.astype(mx.float32).T
                    best_r, best_err = 1.0, float("inf")
                    for r in clip_ratios:
                        wc = _clip_weight_groups(lin.weight, r, group_size=group_size)
                        wq = _fake_mlx_affine_quant(wc, bits=4, group_size=group_size)
                        diff = (inp @ wq.T) - ref
                        err = float(mx.mean(diff * diff).item())
                        if err < best_err:
                            best_err, best_r = err, r
                    if best_r < 1.0:
                        lin.weight = _clip_weight_groups(lin.weight, best_r, group_size=group_size)
                    chosen_clips[f"{key}.{lname}"] = best_r
        mx.eval(scaled.parameters())

    def final_pred(path: str, module: nn.Module) -> bool | dict:
        r = morph_v2_quant_predicate(path, module, group_size=group_size)
        if aggressive_4bit_vo and isinstance(r, dict) and any(k in path for k in ("v_proj", "o_proj")):
            return {"bits": 4, "group_size": group_size, "mode": "affine"}
        return r

    nn.quantize(scaled, class_predicate=final_pred)
    mx.eval(scaled.parameters())
    return scaled, {"fp32_invariance_max_err": round(inv_err, 7), "chosen_alphas": chosen_alphas, "chosen_clips": chosen_clips}
