"""MORPH v2 Experiment E1: Natural-Text Byte LM (Exact MORPH v1 Tiny Shakespeare + Sonnets).

Directly compares against MORPH v1 pinned split (lm/prepare.py, WINDOW=64, PREFIX=16, V=256):
- MORPH v1 5-min 118K capstone: 2.789 BPB plays / 2.491 BPB sonnets (collapsed to T=1 on 100% windows!)
- MORPH v1 30.3M prototype: 3.868 BPB plays / 3.769 BPB sonnets (collapsed to T=4 on 100% windows, lost to bigram 3.625!)
- MORPH v2 ('Inkling-Nano', 0.73M):
    * Arm A: Iso-param non-looped (T=1 fixed, same 4 physical blocks)
    * Arm B: MORPH v2 Mixed-K (1 + 2xT + 1, T in {1..4}) + NorMuon + WSD + EMA
    * Verifies monotonic BPB gain across T=1, 2, 3, 4
    * Verifies non-collapsed Stage-2 Adaptive Halting (KL / Margin)
    * Verifies 4-Bit Mixed-Precision MLX retention + FirstLight loop-drift + M4 latency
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
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "lm"))

from lm.prepare import PREFIX, VOCAB, WINDOW, evaluation_windows, split_data, windows_at  # noqa: E402
from morph_v2.arch import (  # noqa: E402
    MorphV2,
    MorphV2Config,
    fixed_prior_multi_step_loss,
    sample_mixed_k,
)
from morph_v2.optim import HybridNorMuonAdamW, WeightEMA, wsd_lr_mult  # noqa: E402
from morph_v2.quant import (  # noqa: E402
    benchmark_batch1_latency,
    clone_and_quantize_mixed_4bit,
    firstlight_loop_drift,
)


def load_sonnets_windows() -> np.ndarray | None:
    src = ROOT / "lm_followup" / "data" / "source.txt"
    if not src.exists():
        return None
    raw = np.frombuffer(src.read_bytes(), dtype=np.uint8)
    starts = np.arange(0, len(raw) - WINDOW, WINDOW - PREFIX)
    return windows_at(raw, starts)


def score_lm_fixed(model: MorphV2, examples: np.ndarray, n_loops: int, batch_size: int = 64) -> float:
    total_nll = 0.0
    n_scored = 0
    for i in range(0, len(examples), batch_size):
        rows = mx.array(examples[i : i + batch_size])
        logits, _ = model(rows[:, :-1], n_loops=n_loops, return_all_exits=False)
        ce = nn.losses.cross_entropy(logits[:, PREFIX:], rows[:, PREFIX + 1 :], reduction="sum")
        total_nll += float(ce.item())
        n_scored += rows.shape[0] * (WINDOW - PREFIX)
    return round(total_nll / (n_scored * math.log(2.0)), 4)


def score_lm_adaptive(
    model: MorphV2,
    examples: np.ndarray,
    max_loops: int = 4,
    mode: str = "kl",
    threshold: float = 0.03,
    batch_size: int = 64,
) -> dict:
    total_nll = 0.0
    n_scored = 0
    all_depths = []
    for i in range(0, len(examples), batch_size):
        rows = mx.array(examples[i : i + batch_size])
        logits, depths = model.infer_adaptive(
            rows[:, :-1],
            max_loops=max_loops,
            min_loops=1,
            mode=mode,
            threshold=threshold,
            prefix=PREFIX,
        )
        ce = nn.losses.cross_entropy(logits[:, PREFIX:], rows[:, PREFIX + 1 :], reduction="sum")
        total_nll += float(ce.item())
        n_scored += rows.shape[0] * (WINDOW - PREFIX)
        all_depths.extend(depths.tolist())
    hist = np.bincount(np.asarray(all_depths), minlength=max_loops + 1)[1:].tolist()
    return {
        "bpb": round(total_nll / (n_scored * math.log(2.0)), 4),
        "mean_depth": round(float(np.mean(all_depths)), 3),
        "std_depth": round(float(np.std(all_depths)), 3),
        "histogram": hist,
    }


def train_arm(mode: str, steps: int, batch_size: int, seed: int) -> tuple[MorphV2, dict]:
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    train_data = split_data("train")

    cfg = MorphV2Config(
        vocab_size=VOCAB,
        d_model=128,
        d_ff=256,
        n_heads=2,
        n_kv_heads=2,
        n_prelude=1,
        n_core=2,
        n_coda=1,
        max_loops=4 if mode == "mixed_k" else 1,
        mean_loops=2.5 if mode == "mixed_k" else 1.0,
        all_nope=False,
        tie_loop_norms=False,
        use_message_gate=(mode == "mixed_k"),
        use_v0_residual=True,
        use_situ_glu=True,
        gate_rank=16,
        z_loss_weight=1e-4,
        tie_embeddings=True,
        num_classes=None,
    )
    model = MorphV2(cfg)
    mx.eval(model.parameters())
    params = model.parameter_count()
    print(f"[MORPH v2 E1 Byte-LM arm={mode}] params={params:,} steps={steps} B={batch_size}", flush=True)

    opt = HybridNorMuonAdamW(
        muon_lr=0.018,
        adam_lr=3e-3,
        wd_prelude_coda=0.10,
        wd_core=0.05,
        grad_clip=1.0,
    )
    ema = WeightEMA(model, decay=0.995)

    def loss_fn(m, rows, n_loops):
        return fixed_prior_multi_step_loss(
            m, rows[:, :-1], rows[:, PREFIX + 1 :], n_loops=n_loops, prefix=PREFIX, alpha_depth=0.5, k_bwd=4
        )

    value_and_grad = nn.value_and_grad(model, loss_fn)
    t0 = time.perf_counter()
    for step in range(steps):
        starts = rng.integers(0, len(train_data) - WINDOW - 1, size=batch_size)
        rows = mx.array(windows_at(train_data, starts))
        n_loops = sample_mixed_k(rng, max_train_loops=4, tail_max=4) if mode == "mixed_k" else 1
        loss, grads = value_and_grad(model, rows, n_loops)
        lr_m = wsd_lr_mult(step, steps, warmup_frac=0.05, cooldown_frac=0.15)
        opt.update(model, grads, lr_mult=lr_m)
        ema.update(model)
        mx.eval(loss, model.parameters(), opt.state, ema.shadow)
        if (step + 1) % 300 == 0 or step == 0:
            print(f"  [{mode}] step {step+1:4d}/{steps} | T={n_loops} | loss={float(loss.item()):.4f} | elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    train_sec = time.perf_counter() - t0
    ema.apply_to(model)
    mx.eval(model.parameters())
    return model, {"params": params, "steps": steps, "train_seconds": round(train_sec, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default=str(ROOT / "morph_v2" / "results_lm.json"))
    args = ap.parse_args()

    plays_test = evaluation_windows("test")
    sonnets_test = load_sonnets_windows()

    # Arm A: Iso-param non-looped (T=1)
    m_flat, info_flat = train_arm("flat_t1", args.steps, args.batch, args.seed)
    flat_plays = score_lm_fixed(m_flat, plays_test, n_loops=1)
    flat_sonnets = score_lm_fixed(m_flat, sonnets_test, n_loops=1) if sonnets_test is not None else None

    # Arm B: MORPH v2 Mixed-K Inkling-Nano
    m_loop, info_loop = train_arm("mixed_k", args.steps, args.batch, args.seed)
    loop_plays = {f"T={k}": score_lm_fixed(m_loop, plays_test, n_loops=k) for k in (1, 2, 3, 4)}
    loop_sonnets = (
        {f"T={k}": score_lm_fixed(m_loop, sonnets_test, n_loops=k) for k in (1, 2, 3, 4)}
        if sonnets_test is not None
        else None
    )

    # Stage-2 Zero-Training Adaptive Halting (KL)
    adapt_plays = score_lm_adaptive(m_loop, plays_test, max_loops=4, mode="kl", threshold=0.04)
    adapt_sonnets = (
        score_lm_adaptive(m_loop, sonnets_test, max_loops=4, mode="kl", threshold=0.04)
        if sonnets_test is not None
        else None
    )

    # 4-Bit Mixed-Precision MLX Quantization + FirstLight Drift
    q_mixed = clone_and_quantize_mixed_4bit(m_loop, naive_all_4bit=False)
    sample_x = mx.array(plays_test[:32, :-1])
    drift_mixed = firstlight_loop_drift(m_loop, q_mixed, sample_x, max_loops=4)
    q_plays_t4 = score_lm_fixed(q_mixed, plays_test, n_loops=4)
    q_sonnets_t4 = score_lm_fixed(q_mixed, sonnets_test, n_loops=4) if sonnets_test is not None else None
    q_adapt_plays = score_lm_adaptive(q_mixed, plays_test, max_loops=4, mode="kl", threshold=0.05)

    fp_ms = benchmark_batch1_latency(m_loop, sample_x, n_loops=4)
    q_ms = benchmark_batch1_latency(q_mixed, sample_x, n_loops=4)

    results = {
        "experiment": "E1_TinyShakespeare_ByteLM",
        "seed": args.seed,
        "morph_v1_reference": {
            "capstone_118k_plays_bpb": 2.789,
            "capstone_118k_sonnets_bpb": 2.491,
            "capstone_mean_depth": 1.0,
            "proto_30M_plays_bpb": 3.868,
            "proto_30M_sonnets_bpb": 3.769,
            "proto_30M_mean_depth": 4.0,
            "trigram_3byte_plays_bpb": 2.908,
            "trigram_3byte_sonnets_bpb": 2.430,
        },
        "arm_flat_t1": {**info_flat, "plays_bpb": flat_plays, "sonnets_bpb": flat_sonnets},
        "arm_morph_v2_mixed_k": {
            **info_loop,
            "plays_fixed_bpb": loop_plays,
            "sonnets_fixed_bpb": loop_sonnets,
            "plays_adaptive_kl": adapt_plays,
            "sonnets_adaptive_kl": adapt_sonnets,
        },
        "q4_mixed_mlx": {
            "plays_bpb_T4": q_plays_t4,
            "sonnets_bpb_T4": q_sonnets_t4,
            "plays_adaptive_kl": q_adapt_plays,
            "firstlight_drift": drift_mixed,
        },
        "batch1_W64_T4_ms": {"fp32": round(fp_ms, 3), "q4_mixed": round(q_ms, 3)},
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
