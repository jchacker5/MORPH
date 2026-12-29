"""Autoresearch Hypothesis E13: Zero-Inference-Cost LoopMTP + LoopOPD Self-Distillation + Deep-Biased Mixed-K.

Combines three ZERO-inference-overhead training upgrades from Scout 06 (Dory 2.0 LoopOPD),
Scout 15 (Deep-Biased Mixed-K), and Scout 29 (arXiv:2608.03624 LoopMTP):
  1. LoopMTP (training-only auxiliary head predicting token t+2 directly from the looped core
     hidden state h_final, weight=0.15): forces multi-step planning across loops instead of
     greedy 1-token myopic updates. Stripped cleanly before eval/quantization -> 0 extra params!
  2. LoopOPD Online Self-Distillation (weight=0.10): when n_loops >= 2, distills stop_grad(exits[-1])
     softly into earlier exits 0..n_loops-2, closing the T=1..T-1 gap without hurting T_max.
  3. Deep-Biased Mixed-K sampling (p=[0.10, 0.20, 0.30, 0.40] for T=1..4): cures E11's slight T=4
     under-training uptick (2.5591 @ T=3 -> 2.5623 @ T=4) by giving T=4 +60% more direct steps.

Exact apples-to-apples comparison vs E11 main baseline (V=1024 BPE, 1000 steps, B=32, seed=42):
  Baseline on main (52b07ba): 2.5591 FP32 / 2.5623 4-bit MLX Q4 UTF-8 BPB (2,658,589 inference params).
  Strict autoresearch verdict: KEEP & merge PR iff Q4 UTF-8 BPB < 2.5623!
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
from mlx.utils import tree_flatten, tree_unflatten
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "lm"))

from lm.prepare import split_data  # noqa: E402
from morph_v2.arch import MorphV2, MorphV2Config  # noqa: E402
from morph_v2.exp_bpe_lm import FastByteBPE, make_eval_windows, score_utf8_bpb  # noqa: E402
from morph_v2.exp_e11_smear_qksharp_dwq import dwq_lite_polish  # noqa: E402
from morph_v2.optim import HybridNorMuonAdamW, WeightEMA, wsd_lr_mult  # noqa: E402
from morph_v2.quant import (  # noqa: E402
    benchmark_batch1_latency,
    clone_and_quantize_mixed_4bit,
    firstlight_loop_drift,
)


class LoopMTPMorphV2(MorphV2):
    """MorphV2 + training-only 2-step LoopMTP projection (stripped before inference/quantization)."""

    def __init__(self, cfg: MorphV2Config):
        super().__init__(cfg)
        self.mtp_norm = nn.RMSNorm(cfg.d_model, eps=1e-6)
        self.mtp_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.mtp_proj.weight = mx.random.normal(self.mtp_proj.weight.shape, scale=0.02)

    def predict_mtp_t2(self, h_final: mx.array) -> mx.array:
        z = self.mtp_proj(self.mtp_norm(h_final))
        z = self.final_norm(z)
        if self.lm_head is not None:
            return self.lm_head(z).astype(mx.float32)
        return self.embed_tokens.as_linear(z).astype(mx.float32)

    def export_vanilla_morph(self) -> MorphV2:
        """Strip training-only mtp_* modules into a stock MorphV2 (exact 0 extra inference params)."""
        vanilla = MorphV2(self.cfg)
        valid_keys = {k for k, _ in tree_flatten(vanilla.parameters())}
        filtered = [(k, mx.array(v)) for k, v in tree_flatten(self.parameters()) if k in valid_keys]
        vanilla.update(tree_unflatten(filtered))
        mx.eval(vanilla.parameters())
        return vanilla


def sample_deep_biased_k(rng: np.random.Generator) -> int:
    """Deep-biased Mixed-K: T in {1,2,3,4} with p=[0.10, 0.20, 0.30, 0.40]."""
    return int(rng.choice([1, 2, 3, 4], p=[0.10, 0.20, 0.30, 0.40]))


def loop_mtp_opd_loss(
    model: LoopMTPMorphV2,
    rows: mx.array,
    n_loops: int,
    prefix: int = 16,
    alpha_depth: float = 1.0,
    mtp_weight: float = 0.15,
    opd_weight: float = 0.10,
    k_bwd: int = 4,
) -> mx.array:
    tokens = rows[:, :-1]          # len 64 (0..63)
    targets_t1 = rows[:, prefix + 1 :]  # len 48 (17..64)
    targets_t2 = rows[:, prefix + 2 :]  # len 47 (18..64)

    exits, h_final = model(tokens, n_loops=n_loops, return_all_exits=True, k_bwd=k_bwd)

    # 1. Fixed-prior multi-step CE loss (exact E11 formula)
    raw_w = [math.exp(alpha_depth * (t + 1) / n_loops) for t in range(n_loops)]
    total_w = sum(raw_w)
    weights = [w / total_w for w in raw_w]

    loss = mx.array(0.0, dtype=mx.float32)
    for w, logits in zip(weights, exits):
        ce = nn.losses.cross_entropy(logits[:, prefix:], targets_t1, reduction="mean")
        loss = loss + w * ce

    # 2. LoopOPD online self-distillation: stop_grad(exits[-1]) -> exits[0..n_loops-2]
    if opd_weight > 0.0 and n_loops >= 2:
        p_teacher = mx.stop_gradient(mx.softmax(exits[-1][:, prefix:], axis=-1))
        log_p_teacher = mx.log(mx.maximum(p_teacher, 1e-8))
        kd_acc = mx.array(0.0, dtype=mx.float32)
        for t in range(n_loops - 1):
            l_s = exits[t][:, prefix:]
            log_q = l_s - mx.logsumexp(l_s, axis=-1, keepdims=True)
            kd_acc = kd_acc + mx.mean(mx.sum(p_teacher * (log_p_teacher - log_q), axis=-1))
        loss = loss + opd_weight * (kd_acc / float(n_loops - 1))

    # 3. LoopMTP 2-step lookahead auxiliary loss directly on looped core state h_final
    if mtp_weight > 0.0:
        mtp_logits = model.predict_mtp_t2(h_final)[:, prefix:-1]  # positions 16..62 -> targets 18..64
        ce_mtp = nn.losses.cross_entropy(mtp_logits, targets_t2, reduction="mean")
        loss = loss + mtp_weight * ce_mtp

    # 4. Fused FP32 z-loss on final pass
    if model.cfg.z_loss_weight > 0.0:
        lse = mx.logsumexp(exits[-1][:, prefix:], axis=-1)
        loss = loss + model.cfg.z_loss_weight * mx.mean(lse * lse)

    return loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--dwq-steps", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mtp-weight", type=float, default=0.15)
    ap.add_argument("--opd-weight", type=float, default=0.10)
    ap.add_argument("--out", type=str, default=str(ROOT / "morph_v2" / "results_e13_loopmtp_opd.json"))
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
        mean_loops=3.0,
        all_nope=False,
        tie_loop_norms=False,
        use_message_gate=True,
        use_v0_residual=True,
        use_situ_glu=True,
        gate_rank=16,
        z_loss_weight=1e-4,
        tie_embeddings=True,
        use_causal_smear=True,
        qk_sharpness=1.15,
    )
    train_model = LoopMTPMorphV2(cfg)
    mx.eval(train_model.parameters())
    train_params = train_model.parameter_count()
    print(
        f"[Autoresearch E13 LoopMTP+LoopOPD+DeepBias] train_params={train_params:,} "
        f"(mtp={args.mtp_weight}, opd={args.opd_weight}) steps={args.steps}",
        flush=True,
    )

    opt = HybridNorMuonAdamW(muon_lr=0.015, adam_lr=3e-3, wd_prelude_coda=0.10, wd_core=0.05, grad_clip=1.0)
    ema = WeightEMA(train_model, decay=0.994)

    def loss_fn(m, rows, n_loops):
        return loop_mtp_opd_loss(
            m,
            rows,
            n_loops=n_loops,
            prefix=16,
            alpha_depth=1.0,
            mtp_weight=args.mtp_weight,
            opd_weight=args.opd_weight,
            k_bwd=4,
        )

    vg = nn.value_and_grad(train_model, loss_fn)
    t0 = time.perf_counter()
    for step in range(args.steps):
        starts = rng.integers(0, len(train_toks) - 65, size=args.batch)
        rows = mx.array(train_toks[starts[:, None] + np.arange(65)].astype(np.int32))
        n_loops = sample_deep_biased_k(rng)
        loss, grads = vg(train_model, rows, n_loops)
        opt.update(train_model, grads, lr_mult=wsd_lr_mult(step, args.steps, warmup_frac=0.06, cooldown_frac=0.18))
        ema.update(train_model)
        mx.eval(loss, train_model.parameters(), opt.state, ema.shadow)
        if (step + 1) % 250 == 0 or step == 0:
            print(f"  [E13] step {step+1:4d}/{args.steps} | T={n_loops} | loss={float(loss.item()):.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

    train_sec = time.perf_counter() - t0
    ema.apply_to(train_model)
    mx.eval(train_model.parameters())

    # Export to 100% vanilla MorphV2 (0 extra inference params!)
    model = train_model.export_vanilla_morph()
    inf_params = model.parameter_count()
    print(f"  [E13] Exported vanilla MorphV2 inference params={inf_params:,} (delta={inf_params - 2658589:+d})", flush=True)

    fixed = {f"T={k}": score_utf8_bpb(model, test_windows, bpe, n_loops=k, prefix=16) for k in (1, 2, 3, 4)}
    q_mixed = clone_and_quantize_mixed_4bit(model, naive_all_4bit=False)
    sample_x = mx.array(test_windows[:16, :-1])
    drift_pre = firstlight_loop_drift(model, q_mixed, sample_x, max_loops=4)
    q_pre = {f"T={k}": score_utf8_bpb(q_mixed, test_windows, bpe, n_loops=k, prefix=16) for k in (1, 2, 3, 4)}

    dwq_sec = dwq_lite_polish(model, q_mixed, train_toks, steps=args.dwq_steps, batch_size=16)
    drift_post = firstlight_loop_drift(model, q_mixed, sample_x, max_loops=4)
    q_post = {f"T={k}": score_utf8_bpb(q_mixed, test_windows, bpe, n_loops=k, prefix=16) for k in (1, 2, 3, 4)}
    q_ms = benchmark_batch1_latency(q_mixed, sample_x, n_loops=4)

    baseline_q4 = 2.5623
    best_fp32 = min(v["utf8_bpb"] for v in fixed.values())
    best_q4_pre = min(v["utf8_bpb"] for v in q_pre.values())
    best_q4_post = min(v["utf8_bpb"] for v in q_post.values())
    verdict = "KEEP" if best_q4_post < baseline_q4 else "DISCARD"

    res = {
        "experiment": "E13_LoopMTP_LoopOPD_DeepBiasedK",
        "inference_params": inf_params,
        "train_params": train_params,
        "train_seconds": round(train_sec, 2),
        "dwq_seconds": dwq_sec,
        "baseline_main_e11": {"params": 2658589, "fp32_best_bpb": 2.5591, "q4_bpb": baseline_q4, "batch1_q4_ms": 2.617},
        "e13_fp32_fixed": fixed,
        "e13_fp32_best_bpb": best_fp32,
        "q4_before_dwq": {**q_pre, "best_bpb": best_q4_pre},
        "q4_after_dwq": {**q_post, "best_bpb": best_q4_post},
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
