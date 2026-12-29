"""Autoresearch Hypothesis E11: Causal Smear + QK-RMSNorm Sharpness (1.15) + Post-Q4 DWQ-Lite Polish.

Combines three Scout 20 / Scout 45 / Carbon-blueprint upgrades that NEVER interfere with loop state:
  1. Causal Smear (modded-nanogpt): gated 1-token causal shift mixin in Prelude (h[t] += gate * h[t-1]),
     only +256 FP32 params, zero interference with recurrent core state!
  2. QK-RMSNorm Sharpness (s_sharp = 1.15, nanochat / Neon blueprint §3.2E) + deeper loss focus (alpha=1.0).
  3. Post-Q4 DWQ-Lite Polish (pure MLX!): freezes all 4-bit quantized weights and runs 60 steps of
     FP32 KL distillation (Teacher FP32 -> Student Q4) updating ONLY the unquantized FP32 norms,
     AdaLN tables, MessageGate, V0 scalars, Smear gate, and skip_scale — 100% compatible with MLX's
     QuantizedMatmul activation-only VJP!

Exact apples-to-apples comparison vs E3 main baseline (V=1024 BPE, 1000 steps, B=32, seed=42):
  Baseline on main: 2.5694 FP32 / 2.5764 4-bit MLX Q4 UTF-8 BPB.
  Strict autoresearch verdict: KEEP & merge PR iff Q4 UTF-8 BPB < 2.5764!
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "lm"))

from lm.prepare import split_data  # noqa: E402
from morph_v2.arch import (  # noqa: E402
    MorphV2,
    MorphV2Config,
    fixed_prior_multi_step_loss,
    sample_mixed_k,
)
from morph_v2.exp_bpe_lm import FastByteBPE, make_eval_windows, score_utf8_bpb  # noqa: E402
from morph_v2.optim import HybridNorMuonAdamW, WeightEMA, wsd_lr_mult  # noqa: E402
from morph_v2.quant import (  # noqa: E402
    benchmark_batch1_latency,
    clone_and_quantize_mixed_4bit,
    firstlight_loop_drift,
)


class SmearQKSharpMorphV2(MorphV2):
    """MorphV2 + modded-nanogpt Causal Smear (+256 FP32 params) + QK-Norm sharpness 1.15."""

    def __init__(self, cfg: MorphV2Config, qk_sharpness: float = 1.15):
        super().__init__(cfg)
        self.smear_gate = mx.zeros((cfg.d_model,), dtype=mx.float32)
        # Apply nanochat QK-RMSNorm sharpness scaling via initial q_norm weight
        for blk_list in (self.prelude, self.core, self.coda):
            for blk in blk_list:
                blk.attn.q_norm.weight = mx.full((cfg.head_dim,), qk_sharpness, dtype=mx.float32)

    def forward_prelude(self, tokens: mx.array):
        h = self.embed_norm(self.embed_tokens(tokens) * math.sqrt(self.cfg.d_model))
        # Causal 1-token Smear: mix h[t-1] into h[t] (strictly causal: position 0 adds 0)
        z = mx.zeros_like(h[:, :1, :])
        h_prev = mx.concatenate([z, h[:, :-1, :]], axis=1)
        h = h + mx.tanh(self.smear_gate).astype(h.dtype) * h_prev
        v0 = None
        for i, blk in enumerate(self.prelude):
            if i == 0 and self.cfg.use_v0_residual:
                h, v0 = blk(h, v0=None, visit_idx=0, return_v=True)
            else:
                h = blk(h, v0=v0, visit_idx=0)
        return h, v0


def dwq_lite_polish(fp_teacher: SmearQKSharpMorphV2, q_student: SmearQKSharpMorphV2, train_toks: np.ndarray, steps: int = 60, batch_size: int = 16, seed: int = 777) -> float:
    """Freeze all quantized modules; polish ONLY FP32 norms/gates/scalars via multi-loop KL distillation."""
    # Freeze everything, then unfreeze only non-quantized FP32 control & norm parameters
    q_student.freeze()
    for name, mod in q_student.named_modules():
        if isinstance(mod, nn.RMSNorm) or "message_gate" in name:
            mod.unfreeze()
    # Also unfreeze top-level FP32 scalars/tables on model & blocks
    q_student.unfreeze(keys=["smear_gate", "skip_scale"], recurse=False)
    for blk_list in (q_student.prelude, q_student.core, q_student.coda):
        for blk in blk_list:
            if blk.adaln_table is not None:
                blk.unfreeze(keys=["adaln_table"], recurse=False)
            if blk.attn.use_v0:
                blk.attn.unfreeze(keys=["v0_curr", "v0_skip"], recurse=False)
            if blk.attn.is_global_nope:
                blk.attn.unfreeze(keys=["ssmax_s", "ssmax_b"], recurse=False)

    n_trainable = sum(v.size for _, v in tree_flatten(q_student.trainable_parameters()))
    print(f"  [DWQ-Lite] Polishing {n_trainable:,} FP32 control/norm params over {steps} KL steps...", flush=True)

    opt = optim.AdamW(learning_rate=1.5e-3, betas=[0.9, 0.95], weight_decay=0.0, bias_correction=True)
    rng = np.random.default_rng(seed)

    def kd_loss(student, x, t_probs_3, t_probs_4):
        exits, _ = student(x, n_loops=4, return_all_exits=True, k_bwd=4)
        loss = mx.array(0.0, dtype=mx.float32)
        for logits, t_p in ((exits[2][:, 16:], t_probs_3), (exits[3][:, 16:], t_probs_4)):
            log_q = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            kl = mx.sum(t_p * (mx.log(mx.maximum(t_p, 1e-8)) - log_q), axis=-1)
            loss = loss + 0.5 * mx.mean(kl)
        return loss

    vg = nn.value_and_grad(q_student, kd_loss)
    t0 = time.perf_counter()
    for step in range(steps):
        starts = rng.integers(0, len(train_toks) - 65, size=batch_size)
        x = mx.array(train_toks[starts[:, None] + np.arange(64)].astype(np.int32))
        t_exits, _ = fp_teacher(x, n_loops=4, return_all_exits=True)
        t_p3 = mx.stop_gradient(mx.softmax(t_exits[2][:, 16:], axis=-1))
        t_p4 = mx.stop_gradient(mx.softmax(t_exits[3][:, 16:], axis=-1))
        mx.eval(t_p3, t_p4)
        loss, grads = vg(q_student, x, t_p3, t_p4)
        opt.update(q_student, grads)
        mx.eval(loss, q_student.parameters(), opt.state)
        if (step + 1) % 20 == 0 or step == 0:
            print(f"    [DWQ-Lite] step {step+1:2d}/{steps} | kl={float(loss.item()):.5f} | {time.perf_counter()-t0:.1f}s", flush=True)
    return round(time.perf_counter() - t0, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--dwq-steps", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default=str(ROOT / "morph_v2" / "results_e11_smear_dwq.json"))
    args = ap.parse_args()

    train_raw = split_data("train")
    test_raw = split_data("test")
    bpe = FastByteBPE.train(train_raw, vocab_size=1024)
    train_toks = bpe.encode(train_raw)
    test_toks = bpe.encode(test_raw)
    test_windows = make_eval_windows(test_toks, window=64, prefix=16)

    mx.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    cfg = MorphV2Config(
        vocab_size=bpe.vocab_size,
        d_model=256,
        d_ff=512,
        n_heads=4,
        n_kv_heads=2,
        n_prelude=1,
        n_core=2,
        n_coda=1,
        max_loops=4,
        mean_loops=2.5,
        all_nope=False,
        tie_loop_norms=False,
        use_message_gate=True,
        use_v0_residual=True,
        use_situ_glu=True,
        gate_rank=16,
        z_loss_weight=1e-4,
        tie_embeddings=True,
    )
    model = SmearQKSharpMorphV2(cfg, qk_sharpness=1.15)
    mx.eval(model.parameters())
    params = model.parameter_count()
    print(f"[Autoresearch E11 Smear+QK1.15+DWQ] params={params:,} (+{params - 2658333} params) steps={args.steps}", flush=True)

    opt = HybridNorMuonAdamW(muon_lr=0.015, adam_lr=3e-3, wd_prelude_coda=0.10, wd_core=0.05, grad_clip=1.0)
    ema = WeightEMA(model, decay=0.994)

    def loss_fn(m, rows, n_loops):
        return fixed_prior_multi_step_loss(m, rows[:, :-1], rows[:, 17:], n_loops=n_loops, prefix=16, alpha_depth=1.0, k_bwd=4)

    vg = nn.value_and_grad(model, loss_fn)
    t0 = time.perf_counter()
    for step in range(args.steps):
        starts = rng.integers(0, len(train_toks) - 65, size=args.batch)
        rows = mx.array(train_toks[starts[:, None] + np.arange(65)].astype(np.int32))
        n_loops = sample_mixed_k(rng, max_train_loops=4, tail_max=4)
        loss, grads = vg(model, rows, n_loops)
        opt.update(model, grads, lr_mult=wsd_lr_mult(step, args.steps, warmup_frac=0.06, cooldown_frac=0.18))
        ema.update(model)
        mx.eval(loss, model.parameters(), opt.state, ema.shadow)
        if (step + 1) % 250 == 0 or step == 0:
            print(f"  [E11] step {step+1:4d}/{args.steps} | T={n_loops} | loss={float(loss.item()):.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

    train_sec = time.perf_counter() - t0
    ema.apply_to(model)
    mx.eval(model.parameters())

    fixed = {f"T={k}": score_utf8_bpb(model, test_windows, bpe, n_loops=k, prefix=16) for k in (1, 2, 3, 4)}
    q_mixed = clone_and_quantize_mixed_4bit(model, naive_all_4bit=False)
    sample_x = mx.array(test_windows[:16, :-1])
    drift_pre = firstlight_loop_drift(model, q_mixed, sample_x, max_loops=4)
    q_pre_t3 = score_utf8_bpb(q_mixed, test_windows, bpe, n_loops=3, prefix=16)
    q_pre_t4 = score_utf8_bpb(q_mixed, test_windows, bpe, n_loops=4, prefix=16)

    # Apply pure-MLX DWQ-Lite FP32 norm/gate/scalar distillation!
    dwq_sec = dwq_lite_polish(model, q_mixed, train_toks, steps=args.dwq_steps, batch_size=16)
    drift_post = firstlight_loop_drift(model, q_mixed, sample_x, max_loops=4)
    q_post_t3 = score_utf8_bpb(q_mixed, test_windows, bpe, n_loops=3, prefix=16)
    q_post_t4 = score_utf8_bpb(q_mixed, test_windows, bpe, n_loops=4, prefix=16)
    q_ms = benchmark_batch1_latency(q_mixed, sample_x, n_loops=4)

    baseline_q4 = 2.5764
    best_q4_pre = min(q_pre_t3["utf8_bpb"], q_pre_t4["utf8_bpb"])
    best_q4_post = min(q_post_t3["utf8_bpb"], q_post_t4["utf8_bpb"])
    best_fp32 = min(v["utf8_bpb"] for v in fixed.values())
    verdict = "KEEP" if best_q4_post < baseline_q4 else "DISCARD"

    res = {
        "experiment": "E11_CausalSmear_QKSharp115_and_DWQLite",
        "params": params,
        "train_seconds": round(train_sec, 2),
        "dwq_seconds": dwq_sec,
        "baseline_e3": {"params": 2658333, "fp32_best_bpb": 2.5694, "q4_bpb": baseline_q4},
        "e11_fp32_fixed": fixed,
        "e11_fp32_best_bpb": best_fp32,
        "q4_before_dwq": {"T=3": q_pre_t3, "T=4": q_pre_t4, "best_bpb": best_q4_pre},
        "q4_after_dwq": {"T=3": q_post_t3, "T=4": q_post_t4, "best_bpb": best_q4_post},
        "delta_q4_bpb_vs_main": round(best_q4_post - baseline_q4, 4),
        "verdict": verdict,
        "firstlight_before_dwq": drift_pre,
        "firstlight_after_dwq": drift_post,
        "batch1_q4_ms": round(q_ms, 3),
    }
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
