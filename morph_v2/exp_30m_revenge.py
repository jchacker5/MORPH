"""MORPH v2 Experiment E2: 30M Prototype Revenge on Apple M4 (32 GB, MLX).

Directly avenges MORPH v1's 30.32M prototype (MODEL_CARD.md):
- MORPH v1 30.3M (2,048 updates, B=4, W=64 -> 524,288 bytes):
    * Collapsed to T=4 on 100% of windows
    * Plays Test BPB: 3.868 (lost to smoothed bigram 3.625 and fixed-1 3.641!)
- MORPH v2 Micro-30M (28.8M unique params, 76.0M effective @ T=4, 128-aligned):
    * Middle-Cycle 2 + 5xT + 2, d=512, d_ff=1536, n_heads=8, n_kv_heads=4 (GQA 2:1)
    * Peri-LN + per-loop RMSNorm + AdaLN + Inkling 4-query FP32 MessageGate + V0 + SiTU-GLU
    * NorMuon (5-step Polar Express + CWD) + Aux-AdamW (bias_correction=True) + WSD + EMA
    * Evaluates BOTH at matched 524K-byte budget AND after full short M4 run,
      plus 4-bit Mixed-Precision MLX quantization, FirstLight drift, M4 latency, and sample generation!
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


def score_plays(model: MorphV2, examples: np.ndarray, n_loops: int, batch_size: int = 32) -> float:
    total_nll = 0.0
    n_scored = 0
    for i in range(0, len(examples), batch_size):
        rows = mx.array(examples[i : i + batch_size])
        logits, _ = model(rows[:, :-1], n_loops=n_loops, return_all_exits=False)
        ce = nn.losses.cross_entropy(logits[:, PREFIX:], rows[:, PREFIX + 1 :], reduction="sum")
        total_nll += float(ce.item())
        n_scored += rows.shape[0] * (WINDOW - PREFIX)
    return round(total_nll / (n_scored * math.log(2.0)), 4)


def score_plays_adaptive_state_delta(
    model: MorphV2,
    examples: np.ndarray,
    max_loops: int = 4,
    threshold: float = 0.35,
    cos_threshold: float = 0.08,
    batch_size: int = 32,
) -> dict:
    total_nll = 0.0
    n_scored = 0
    all_depths = []
    for i in range(0, len(examples), batch_size):
        rows = mx.array(examples[i : i + batch_size])
        logits, depths = model.infer_adaptive(
            rows[:, :-1],
            max_loops=max_loops,
            min_loops=2,
            mode="state_delta",
            threshold=threshold,
            cos_threshold=cos_threshold,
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


def generate_sample(model: MorphV2, prompt: str, n_bytes: int = 120, n_loops: int = 4, temp: float = 0.8, seed: int = 73) -> str:
    rng = np.random.default_rng(seed)
    buf = list(prompt.encode("utf-8"))
    for _ in range(n_bytes):
        ctx = buf[-WINDOW:]
        x = mx.array([ctx], dtype=mx.int32)
        logits, _ = model(x, n_loops=n_loops, return_all_exits=False)
        next_l = np.asarray(logits[0, -1].astype(mx.float32)) / max(temp, 1e-4)
        next_l = next_l - next_l.max()
        probs = np.exp(next_l)
        probs = probs / probs.sum()
        nxt = int(rng.choice(VOCAB, p=probs))
        buf.append(nxt)
    return bytes(buf).decode("utf-8", errors="replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", type=str, default=str(ROOT / "morph_v2" / "results_e2_30m.json"))
    args = ap.parse_args()

    # Cap wired/cache memory cleanly on 32GB M4
    info = mx.metal.device_info()
    max_ws = int(info.get("max_recommended_working_set_size", 24 * 1024**3))
    mx.set_wired_limit(int(0.75 * max_ws))
    mx.set_cache_limit(4 * 1024**3)

    mx.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    train_data = split_data("train")
    plays_test = evaluation_windows("test")

    cfg = MorphV2Config(
        vocab_size=VOCAB,
        d_model=512,
        d_ff=1536,
        n_heads=8,
        n_kv_heads=4,
        n_prelude=2,
        n_core=5,
        n_coda=2,
        max_loops=4,
        mean_loops=2.5,
        all_nope=False,
        tie_loop_norms=False,
        use_message_gate=True,
        use_v0_residual=True,
        use_situ_glu=True,
        gate_rank=32,
        z_loss_weight=1e-4,
        tie_embeddings=True,
        num_classes=None,
    )
    model = MorphV2(cfg)
    mx.eval(model.parameters())
    params = model.parameter_count()
    # Matched-byte milestone: 524,288 bytes / (B * WINDOW)
    matched_step = max(1, 524_288 // (args.batch * WINDOW))
    print(f"[MORPH v2 E2 30M Revenge] params={params:,} steps={args.steps} B={args.batch} matched_524k_step={matched_step}", flush=True)

    opt = HybridNorMuonAdamW(
        muon_lr=0.012,
        adam_lr=2e-3,
        wd_prelude_coda=0.10,
        wd_core=0.05,
        grad_clip=1.0,
    )
    ema = WeightEMA(model, decay=0.992)

    def loss_fn(m, rows, n_loops):
        return fixed_prior_multi_step_loss(
            m, rows[:, :-1], rows[:, PREFIX + 1 :], n_loops=n_loops, prefix=PREFIX, alpha_depth=0.5, k_bwd=4
        )

    value_and_grad = nn.value_and_grad(model, loss_fn)
    matched_bpb = None
    mx.reset_peak_memory()
    t0 = time.perf_counter()

    for step in range(args.steps):
        starts = rng.integers(0, len(train_data) - WINDOW - 1, size=args.batch)
        rows = mx.array(windows_at(train_data, starts))
        n_loops = sample_mixed_k(rng, max_train_loops=4, tail_max=4)
        loss, grads = value_and_grad(model, rows, n_loops)
        lr_m = wsd_lr_mult(step, args.steps, warmup_frac=0.08, cooldown_frac=0.20)
        opt.update(model, grads, lr_mult=lr_m)
        ema.update(model)
        mx.eval(loss, model.parameters(), opt.state, ema.shadow)

        if (step + 1) == matched_step:
            # Evaluate at exact MORPH v1 524,288-byte budget!
            matched_bpb = {f"T={k}": score_plays(model, plays_test[:512], n_loops=k) for k in (1, 2, 4)}
            print(f"  [MATCHED 524K BYTES @ step {step+1}] plays_bpb={matched_bpb}", flush=True)

        if (step + 1) % 100 == 0 or step == 0:
            print(f"  step {step+1:4d}/{args.steps} | T={n_loops} | loss={float(loss.item()):.4f} | elapsed={time.perf_counter()-t0:.1f}s", flush=True)
        if (step + 1) % 200 == 0:
            mx.clear_cache()

    train_sec = time.perf_counter() - t0
    peak_mem_gb = round(mx.get_peak_memory() / (1024**3), 3)

    # Evaluate EMA weights
    ema.apply_to(model)
    mx.eval(model.parameters())

    plays_fixed = {f"T={k}": score_plays(model, plays_test, n_loops=k) for k in (1, 2, 3, 4)}
    plays_adapt = score_plays_adaptive_state_delta(model, plays_test, max_loops=4, threshold=0.35, cos_threshold=0.08)

    # 4-Bit Mixed-Precision MLX Quantization + FirstLight Drift + Latency + Sample
    q_mixed = clone_and_quantize_mixed_4bit(model, naive_all_4bit=False)
    sample_x = mx.array(plays_test[:16, :-1])
    drift = firstlight_loop_drift(model, q_mixed, sample_x, max_loops=4)
    q_plays_t4 = score_plays(q_mixed, plays_test, n_loops=4)
    q_plays_adapt = score_plays_adaptive_state_delta(q_mixed, plays_test, max_loops=4, threshold=0.38, cos_threshold=0.09)

    fp_ms = benchmark_batch1_latency(model, sample_x, n_loops=4, warmup=3, iters=20)
    q_ms = benchmark_batch1_latency(q_mixed, sample_x, n_loops=4, warmup=3, iters=20)
    sample_txt = generate_sample(q_mixed, "KING HENRY:\n", n_bytes=120, n_loops=4, temp=0.75, seed=73)

    results = {
        "experiment": "E2_30M_Prototype_Revenge",
        "params": params,
        "steps": args.steps,
        "input_bytes": args.steps * args.batch * WINDOW,
        "train_seconds": round(train_sec, 2),
        "training_peak_mlx_gb": peak_mem_gb,
        "morph_v1_30M_reference": {
            "params": 30321217,
            "input_bytes": 524288,
            "plays_bpb": 3.868,
            "fixed1_bpb": 3.641,
            "bigram_bpb": 3.625,
            "trigram_bpb": 2.908,
            "mean_depth": 4.0,
        },
        "matched_524k_bytes_bpb": matched_bpb,
        "fp32_plays_fixed_bpb": plays_fixed,
        "fp32_plays_adaptive_state_delta": plays_adapt,
        "q4_mixed_mlx": {
            "plays_bpb_T4": q_plays_t4,
            "plays_adaptive_state_delta": q_plays_adapt,
            "firstlight_drift": drift,
        },
        "batch1_W64_T4_ms": {"fp32": round(fp_ms, 3), "q4_mixed": round(q_ms, 3)},
        "q4_generated_sample": sample_txt,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
