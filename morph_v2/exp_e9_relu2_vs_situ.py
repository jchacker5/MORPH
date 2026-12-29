"""Autoresearch Hypothesis E9: 2-Matrix ReLU^2 FFN vs 3-Matrix Soft-Capped SiTU-GLU in 4-Bit MLX.

Tests Scout 33's exact tradeoff on E3 Byte-Level BPE (V=1024, exact matched params ~2.66M):
- Baseline (E3 on main): 3-matrix SiTU-GLU (d_ff=512, caps 4.0/25.0) -> 2.5694 FP32 / 2.5764 Q4 UTF-8 BPB
- Candidate (E9): 2-matrix ReLU^2 (d_ff=768, 1.5x wider FFN at identical param count!)
- Strict autoresearch decision rule:
    KEEP iff Candidate 4-bit MLX Q4 UTF-8 BPB < Baseline 4-bit MLX Q4 UTF-8 BPB (same seed/steps/data).
    Otherwise DISCARD (close PR with measured evidence confirming SiTU-GLU wins for 4-bit loopers).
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
from morph_v2.arch import MorphV2, MorphV2Config, fixed_prior_multi_step_loss, sample_mixed_k  # noqa: E402
from morph_v2.exp_bpe_lm import FastByteBPE, make_eval_windows, score_utf8_bpb  # noqa: E402
from morph_v2.optim import HybridNorMuonAdamW, WeightEMA, wsd_lr_mult  # noqa: E402
from morph_v2.quant import benchmark_batch1_latency, clone_and_quantize_mixed_4bit, firstlight_loop_drift  # noqa: E402


class ReLU2FFN(nn.Module):
    """2-matrix Squared-ReLU FFN (d_ff = 1.5x SwiGLU for exact iso-parameter budget)."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        a = nn.relu(self.up_proj(x))
        return self.down_proj(a * a)


class ReLU2MorphV2(MorphV2):
    """MorphV2 replacing 3-matrix SiTU-GLU with iso-param 2-matrix ReLU^2 FFN."""

    def __init__(self, cfg: MorphV2Config):
        super().__init__(cfg)
        for blk_list in (self.prelude, self.core, self.coda):
            for blk in blk_list:
                blk.ffn = ReLU2FFN(cfg.d_model, cfg.d_ff)
        self._apply_mup_init_relu2()

    def _apply_mup_init_relu2(self):
        import math
        cfg = self.cfg
        m_N = max(1.0, cfg.d_model / 256.0)
        sigma_in = 0.02 / math.sqrt(m_N)
        sigma_out = 0.02 / math.sqrt(2.0 * cfg.eff_depth * m_N)
        for blk_list in (self.prelude, self.core, self.coda):
            for blk in blk_list:
                blk.ffn.up_proj.weight = mx.random.normal(blk.ffn.up_proj.weight.shape, scale=sigma_in)
                blk.ffn.down_proj.weight = mx.random.normal(blk.ffn.down_proj.weight.shape, scale=sigma_out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default=str(ROOT / "morph_v2" / "results_e9_relu2.json"))
    args = ap.parse_args()

    train_raw = split_data("train")
    test_raw = split_data("test")
    bpe = FastByteBPE.train(train_raw, vocab_size=1024)
    train_toks = bpe.encode(train_raw)
    test_toks = bpe.encode(test_raw)
    test_windows = make_eval_windows(test_toks, window=64, prefix=16)

    mx.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    # Exact iso-param: 3 * 256 * 512 == 2 * 256 * 768 (128-aligned!)
    cfg = MorphV2Config(
        vocab_size=bpe.vocab_size,
        d_model=256,
        d_ff=768,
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
        use_situ_glu=False,
        gate_rank=16,
        z_loss_weight=1e-4,
        tie_embeddings=True,
    )
    model = ReLU2MorphV2(cfg)
    mx.eval(model.parameters())
    params = model.parameter_count()
    print(f"[Autoresearch E9 ReLU^2] params={params:,} (baseline SiTU-GLU=2,658,333) steps={args.steps}", flush=True)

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
            print(f"  [E9 ReLU^2] step {step+1:4d}/{args.steps} | T={n_loops} | loss={float(loss.item()):.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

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
    verdict = "KEEP" if best_q4 < baseline_q4 else "DISCARD"

    res = {
        "experiment": "E9_ReLU2_vs_SiTU_GLU",
        "params": params,
        "train_seconds": round(train_sec, 2),
        "baseline_situ_glu": {"params": 2658333, "fp32_best_bpb": 2.5694, "q4_bpb": baseline_q4},
        "relu2_fixed": fixed,
        "relu2_q4_T3": q_t3,
        "relu2_q4_T4": q_t4,
        "relu2_q4_best_bpb": best_q4,
        "delta_q4_bpb": round(best_q4 - baseline_q4, 4),
        "verdict": verdict,
        "firstlight_drift": drift,
        "batch1_q4_ms": round(q_ms, 3),
    }
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
