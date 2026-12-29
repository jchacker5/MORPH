"""MORPH v2 Experiment E4: Boolean Reasoning & Length Extrapolation (32..128 -> 1024).

Directly compares against MORPH v1 pinned task (reasoning/common.py):
- MORPH v1 reference:
    * Random-depth ID (32-128): 95.66%
    * Adaptive-depth ID (32-128): 85.53% (qualified checkpoint 94.36%, missed 95% gate)
    * Fixed-2 L=1024 extrapolation: 65.63%
    * Adaptive L=1024 extrapolation: 56.25%
- MORPH v2 fixes:
    * Middle-Cycle Sandwich (1 + 2xT + 1) + Peri-LN + All-NoPE + SSMax + QK-RMSNorm
    * Inkling 4-query FP32 MessageGate + ResFormer V0 + SiTU-GLU + Prelude->Coda skip
    * Stage-1 Decoupled Mixed-K training (no halting entanglement!) + NorMuon + WSD + EMA
    * Stage-2 Zero-Training Logit-Margin Adaptive Halting (calibrated post-Q4!)
    * 4-Bit Mixed-Precision MLX quantization + FirstLight loop-drift audit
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
sys.path.insert(0, str(ROOT / "reasoning"))

from reasoning.common import ID_LENGTHS, VOCAB, generate  # noqa: E402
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


def evaluate_fixed(model: MorphV2, lengths: tuple[int, ...], passes: int, n_examples: int = 384, seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)
    per_len = {}
    all_correct = 0
    all_total = 0
    for L in lengths:
        correct = 0
        batch = 64 if L <= 256 else 32
        n_batches = n_examples // batch
        for _ in range(n_batches):
            toks, labels, _ = generate(rng, batch, L, depth_range=(1, 3))
            logits, _ = model(mx.array(toks), n_loops=passes, return_all_exits=False)
            preds = np.asarray(mx.argmax(logits, axis=-1))
            correct += int(np.sum(preds == labels))
        total = n_batches * batch
        per_len[str(L)] = round(100.0 * correct / total, 2)
        all_correct += correct
        all_total += total
    return {"overall_acc": round(100.0 * all_correct / all_total, 2), "per_length": per_len}


def evaluate_adaptive(
    model: MorphV2,
    lengths: tuple[int, ...],
    max_loops: int = 4,
    min_loops: int = 1,
    threshold: float = 4.0,
    n_examples: int = 384,
    seed: int = 2026,
) -> dict:
    rng = np.random.default_rng(seed)
    per_len = {}
    all_correct = 0
    all_total = 0
    all_depths = []
    depth_by_ops = {1: [], 2: [], 3: []}
    for L in lengths:
        correct = 0
        lens_depths = []
        batch = 64 if L <= 256 else 32
        n_batches = n_examples // batch
        for _ in range(n_batches):
            toks, labels, counts = generate(rng, batch, L, depth_range=(1, 3))
            logits, depths = model.infer_adaptive(
                mx.array(toks),
                max_loops=max_loops,
                min_loops=min_loops,
                mode="margin",
                threshold=threshold,
            )
            preds = np.asarray(mx.argmax(logits, axis=-1))
            correct += int(np.sum(preds == labels))
            lens_depths.extend(depths.tolist())
            all_depths.extend(depths.tolist())
            for op_c, d in zip(counts.tolist(), depths.tolist()):
                if op_c in depth_by_ops:
                    depth_by_ops[op_c].append(d)
        total = n_batches * batch
        per_len[str(L)] = {
            "acc": round(100.0 * correct / total, 2),
            "mean_depth": round(float(np.mean(lens_depths)), 3),
        }
        all_correct += correct
        all_total += total
    hist = np.bincount(np.asarray(all_depths), minlength=max_loops + 1)[1:].tolist()
    return {
        "overall_acc": round(100.0 * all_correct / all_total, 2),
        "mean_depth": round(float(np.mean(all_depths)), 3),
        "std_depth": round(float(np.std(all_depths)), 3),
        "histogram": hist,
        "mean_depth_by_op_count": {str(k): round(float(np.mean(v)), 3) for k, v in depth_by_ops.items() if v},
        "per_length": per_len,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--all-nope", action="store_true", default=True)
    ap.add_argument("--use-rope", action="store_true", help="Ablation: disable All-NoPE and use hybrid RoPE")
    ap.add_argument("--out", type=str, default=str(ROOT / "morph_v2" / "results_reasoning.json"))
    args = ap.parse_args()

    all_nope = not args.use_rope
    mx.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    cfg = MorphV2Config(
        vocab_size=VOCAB,
        d_model=128,
        d_ff=256,
        n_heads=2,
        n_kv_heads=2,
        n_prelude=1,
        n_core=2,
        n_coda=1,
        max_loops=4,
        mean_loops=2.5,
        all_nope=all_nope,
        tie_loop_norms=True,  # Tied core norms for unbounded depth & length extrapolation
        use_message_gate=True,
        use_v0_residual=True,
        use_situ_glu=True,
        gate_rank=16,
        z_loss_weight=1e-4,
        num_classes=2,
        norm_reg_weight=0.01,
    )
    model = MorphV2(cfg)
    mx.eval(model.parameters())
    params = model.parameter_count()
    print(f"[MORPH v2 E4 Boolean] params={params:,} all_nope={all_nope} steps={args.steps} seed={args.seed}", flush=True)

    opt = HybridNorMuonAdamW(
        muon_lr=0.015,
        adam_lr=3e-3,
        wd_prelude_coda=0.05,
        wd_core=0.02,
        grad_clip=1.0,
    )
    ema = WeightEMA(model, decay=0.995)

    def loss_fn(m, toks, labels, n_loops):
        return fixed_prior_multi_step_loss(m, toks, labels, n_loops=n_loops, prefix=0, alpha_depth=0.5, k_bwd=4)

    value_and_grad = nn.value_and_grad(model, loss_fn)

    t0 = time.perf_counter()
    for step in range(args.steps):
        L = int(rng.choice(ID_LENGTHS))
        n_loops = sample_mixed_k(rng, max_train_loops=4, tail_max=4)
        toks, labels, _ = generate(rng, args.batch, L, depth_range=(1, 3))
        loss, grads = value_and_grad(model, mx.array(toks), mx.array(labels), n_loops)
        lr_m = wsd_lr_mult(step, args.steps, warmup_frac=0.08, cooldown_frac=0.20)
        opt.update(model, grads, lr_mult=lr_m)
        ema.update(model)
        mx.eval(loss, model.parameters(), opt.state, ema.shadow)
        if (step + 1) % 200 == 0 or step == 0:
            print(f"  step {step+1:4d}/{args.steps} | L={L:3d} T={n_loops} | loss={float(loss.item()):.4f} | elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    train_sec = time.perf_counter() - t0

    # Evaluate EMA weights
    ema.apply_to(model)
    mx.eval(model.parameters())

    id_fixed = {f"T={k}": evaluate_fixed(model, ID_LENGTHS, passes=k, n_examples=384, seed=701) for k in (1, 2, 3, 4)}
    ood_lengths = (256, 512, 1024)
    ood_fixed = {f"T={k}": evaluate_fixed(model, ood_lengths, passes=k, n_examples=256, seed=909) for k in (2, 4, 6)}

    # Stage-2 Zero-Training Adaptive Halting (Logit Margin)
    id_adapt = evaluate_adaptive(model, ID_LENGTHS, max_loops=4, min_loops=1, threshold=5.0, n_examples=384, seed=701)
    ood_adapt = evaluate_adaptive(model, ood_lengths, max_loops=4, min_loops=1, threshold=5.0, n_examples=256, seed=909)

    # 4-Bit Mixed-Precision MLX Quantization + FirstLight Drift Audit
    q_mixed = clone_and_quantize_mixed_4bit(model, naive_all_4bit=False)
    q_naive = clone_and_quantize_mixed_4bit(model, naive_all_4bit=True)
    sample_toks, _, _ = generate(np.random.default_rng(123), 32, 128, depth_range=(1, 3))
    drift_mixed = firstlight_loop_drift(model, q_mixed, mx.array(sample_toks), max_loops=4)
    drift_naive = firstlight_loop_drift(model, q_naive, mx.array(sample_toks), max_loops=4)

    q_mixed_id = evaluate_fixed(q_mixed, ID_LENGTHS, passes=4, n_examples=384, seed=701)
    q_mixed_ood = evaluate_fixed(q_mixed, ood_lengths, passes=4, n_examples=256, seed=909)
    q_mixed_adapt = evaluate_adaptive(q_mixed, ID_LENGTHS, max_loops=4, min_loops=1, threshold=4.5, n_examples=384, seed=701)
    q_naive_ood = evaluate_fixed(q_naive, ood_lengths, passes=4, n_examples=256, seed=909)

    fp_ms = benchmark_batch1_latency(model, mx.array(sample_toks), n_loops=4)
    q_ms = benchmark_batch1_latency(q_mixed, mx.array(sample_toks), n_loops=4)

    results = {
        "experiment": "E4_Boolean_Reasoning_Extrapolation",
        "params": params,
        "steps": args.steps,
        "seed": args.seed,
        "all_nope": all_nope,
        "train_seconds": round(train_sec, 2),
        "morph_v1_reference": {
            "id_random_acc": 95.66,
            "id_adaptive_acc": 85.53,
            "ood_1024_fixed2_acc": 65.63,
            "ood_1024_adaptive_acc": 56.25,
        },
        "fp32_id_fixed": id_fixed,
        "fp32_ood_fixed": ood_fixed,
        "fp32_id_adaptive": id_adapt,
        "fp32_ood_adaptive": ood_adapt,
        "q4_mixed_id_T4": q_mixed_id,
        "q4_mixed_ood_T4": q_mixed_ood,
        "q4_mixed_id_adaptive": q_mixed_adapt,
        "q4_naive_ood_T4": q_naive_ood,
        "firstlight_mixed_4bit": drift_mixed,
        "firstlight_naive_4bit": drift_naive,
        "batch1_L128_T4_ms": {"fp32": round(fp_ms, 3), "q4_mixed": round(q_ms, 3)},
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
