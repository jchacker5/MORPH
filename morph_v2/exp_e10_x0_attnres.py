"""Autoresearch Hypothesis E10: modded-nanogpt Per-Visit (resid_lambda, x0_lambda) + Block AttnRes Readout.

Combines Scout 45 (modded-nanogpt x0 residual lambdas) + Scout 47 (Moonshot/Kimi Block AttnRes
depth-wise attention readout over [e, h_1, ..., h_t] with zero-init FP32 pseudo-query) inside MorphV2:
- Only +272 scalar/vector FP32 parameters (+0.01% overhead!), NEVER quantized to 4-bit!
- Exact apples-to-apples test vs E3 main baseline (V=1024 BPE, 1000 steps, B=32, seed=42):
    Baseline on main: 2.5694 FP32 / 2.5764 4-bit MLX Q4 UTF-8 BPB.
- Strict autoresearch rule: KEEP & merge PR iff Q4 UTF-8 BPB < 2.5764, else DISCARD & close PR!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "lm"))

from lm.prepare import split_data  # noqa: E402
from morph_v2.arch import (  # noqa: E402
    MorphV2,
    MorphV2Config,
    fixed_prior_multi_step_loss,
    rms_norm_no_gain,
    sample_mixed_k,
)
from morph_v2.exp_bpe_lm import FastByteBPE, make_eval_windows, score_utf8_bpb  # noqa: E402
from morph_v2.optim import HybridNorMuonAdamW, WeightEMA, wsd_lr_mult  # noqa: E402
from morph_v2.quant import (  # noqa: E402
    benchmark_batch1_latency,
    clone_and_quantize_mixed_4bit,
    firstlight_loop_drift,
)


class X0AttnResMorphV2(MorphV2):
    """MorphV2 + per-visit (resid_lambda, x0_lambda) + zero-init FP32 Block AttnRes depth readout."""

    def __init__(self, cfg: MorphV2Config):
        super().__init__(cfg)
        # Per-visit per-core-block (resid_lambda, x0_lambda) initialized to exact identity (1.0, 0.0)
        self.v0_resid_lam = mx.ones((cfg.max_loops, cfg.n_core), dtype=mx.float32)
        self.v0_x0_lam = mx.zeros((cfg.max_loops, cfg.n_core), dtype=mx.float32)
        # Zero-init FP32 pseudo-query for Block AttnRes depth readout over [e, h_1..h_t]
        self.attn_res_q = mx.zeros((cfg.d_model,), dtype=mx.float32)

    def forward_core_step(self, h, e, v0, summaries, step_idx):
        if step_idx > 0 and self.message_gate is not None:
            h = self.message_gate(h, summaries)
        vi = min(step_idx, self.v0_resid_lam.shape[0] - 1)
        new_summaries = [e]
        for l_idx, blk in enumerate(self.core):
            rl = self.v0_resid_lam[vi, l_idx].astype(h.dtype)
            xl = self.v0_x0_lam[vi, l_idx].astype(h.dtype)
            h = rl * h + xl * e
            h = blk(h, v0=v0, visit_idx=step_idx)
            new_summaries.append(h)
        return h, new_summaries

    def _decode_coda_attnres(self, depth_states: list[mx.array], e: mx.array, v0):
        # Block AttnRes over all depth checkpoints [e, h_1, ..., h_t]
        U = mx.stack([rms_norm_no_gain(s).astype(mx.float32) for s in depth_states], axis=-2)  # (B,S,M,D)
        V = mx.stack([s.astype(mx.float32) for s in depth_states], axis=-2)
        scores = mx.einsum("d,bsmd->bsm", self.attn_res_q, U) * (self.cfg.d_model ** -0.5)
        w = mx.softmax(scores, axis=-1)
        h_agg = mx.einsum("bsm,bsmd->bsd", w, V).astype(e.dtype)
        return self._decode_coda(h_agg, e, v0)

    def __call__(self, tokens: mx.array, n_loops: int, return_all_exits: bool = False, k_bwd: int = 4):
        e, v0 = self.forward_prelude(tokens)
        h = e
        summaries = [e]
        depth_states = [e]
        exits = []
        detach_before = max(0, n_loops - k_bwd)

        for t in range(n_loops):
            if t == detach_before and detach_before > 0:
                h = mx.stop_gradient(h)
                summaries = [mx.stop_gradient(s) for s in summaries]
                depth_states = [mx.stop_gradient(s) for s in depth_states]
            h, summaries = self.forward_core_step(h, e, v0, summaries, step_idx=t)
            depth_states.append(h)
            if return_all_exits or t == n_loops - 1:
                exits.append(self._decode_coda_attnres(depth_states, e, v0))

        if return_all_exits:
            return exits, h
        return exits[-1], h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default=str(ROOT / "morph_v2" / "results_e10_x0_attnres.json"))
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
    model = X0AttnResMorphV2(cfg)
    mx.eval(model.parameters())
    params = model.parameter_count()
    print(f"[Autoresearch E10 x0+AttnRes] params={params:,} (+{params - 2658333} scalars) steps={args.steps}", flush=True)

    opt = HybridNorMuonAdamW(muon_lr=0.015, adam_lr=3e-3, wd_prelude_coda=0.10, wd_core=0.05, grad_clip=1.0)
    ema = WeightEMA(model, decay=0.994)

    def loss_fn(m, rows, n_loops):
        return fixed_prior_multi_step_loss(m, rows[:, :-1], rows[:, 17:], n_loops=n_loops, prefix=16, alpha_depth=0.5, k_bwd=4)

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
            print(f"  [E10 x0+AttnRes] step {step+1:4d}/{args.steps} | T={n_loops} | loss={float(loss.item()):.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

    train_sec = time.perf_counter() - t0
    ema.apply_to(model)
    mx.eval(model.parameters())

    fixed = {f"T={k}": score_utf8_bpb(model, test_windows, bpe, n_loops=k, prefix=16) for k in (1, 2, 3, 4)}
    q_mixed = clone_and_quantize_mixed_4bit(model, naive_all_4bit=False)
    sample_x = mx.array(test_windows[:16, :-1])
    drift = firstlight_loop_drift(model, q_mixed, sample_x, max_loops=4)
    q_t3 = score_utf8_bpb(q_mixed, test_windows, bpe, n_loops=3, prefix=16)
    q_t4 = score_utf8_bpb(q_mixed, test_windows, bpe, n_loops=4, prefix=16)
    q_ms = benchmark_batch1_latency(q_mixed, sample_x, n_loops=4)

    baseline_q4 = 2.5764
    best_q4 = min(q_t3["utf8_bpb"], q_t4["utf8_bpb"])
    best_fp32 = min(v["utf8_bpb"] for v in fixed.values())
    verdict = "KEEP" if best_q4 < baseline_q4 else "DISCARD"

    res = {
        "experiment": "E10_X0_ResidLambdas_and_BlockAttnRes",
        "params": params,
        "train_seconds": round(train_sec, 2),
        "baseline_e3": {"params": 2658333, "fp32_best_bpb": 2.5694, "q4_bpb": baseline_q4},
        "e10_fixed": fixed,
        "e10_fp32_best_bpb": best_fp32,
        "e10_q4_T3": q_t3,
        "e10_q4_T4": q_t4,
        "e10_q4_best_bpb": best_q4,
        "delta_q4_bpb": round(best_q4 - baseline_q4, 4),
        "verdict": verdict,
        "learned_resid_lam": np.round(np.asarray(model.v0_resid_lam), 3).tolist(),
        "learned_x0_lam": np.round(np.asarray(model.v0_x0_lam), 3).tolist(),
        "firstlight_drift": drift,
        "batch1_q4_ms": round(q_ms, 3),
    }
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
