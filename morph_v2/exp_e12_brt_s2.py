"""Autoresearch Hypothesis E12: 2-Stage Block Recursive Topology (BRT S=2: P - [B1]^T - [B2]^T - C).

Grounded in Scout 34 (arXiv:2610.24998, Block Recursive Transformers) + Scout 50 (Apple M4 8 MB SLC):
  - Mainline Middle-Cycle runs [core.0 -> core.1]^T (alternating RoPE and NoPE+SSMax each loop).
  - BRT S=2 loops core.0 in place T times (local 0.75-p-RoPE refinement), then loops core.1 in place
    T times (global NoPE+SSMax refinement) — exact 0 extra parameters (2,658,589) and exact same
    2*T core block evaluations, while halving the per-stage working set for M4 SLC locality!

Exact apples-to-apples comparison vs E11 main baseline (V=1024 BPE, 1000 steps, B=32, seed=42):
  Baseline on main (52b07ba): 2.5591 FP32 / 2.5623 4-bit MLX Q4 UTF-8 BPB (2.617 ms B=1 Q4).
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
    model_memory_bytes,
)


class BRTS2MorphV2(MorphV2):
    """Exact iso-parameter BRT S=2 topology: Prelude -> [core.0]^T -> [core.1]^T -> Coda."""

    def __call__(
        self,
        tokens: mx.array,
        n_loops: int,
        return_all_exits: bool = False,
        k_bwd: int = 4,
    ):
        e, v0 = self.forward_prelude(tokens)

        # Stage 1: loop core[0] (local 0.75-p-RoPE) in place n_loops times
        h = e
        summaries_0 = [e]
        for t in range(n_loops):
            if t > 0 and self.message_gate is not None:
                h = self.message_gate(h, summaries_0)
            h = self.core[0](h, v0=v0, visit_idx=t)
            summaries_0 = [e, h]

        # Stage 2: loop core[1] (global NoPE+SSMax) in place n_loops times
        e1 = h
        summaries_1 = [e, e1]
        exits = []
        for t in range(n_loops):
            if t > 0 and self.message_gate is not None:
                h = self.message_gate(h, summaries_1)
            h = self.core[1](h, v0=v0, visit_idx=t)
            summaries_1 = [e, e1, h]
            if return_all_exits or t == n_loops - 1:
                exits.append(self._decode_coda(h, e, v0))

        if return_all_exits:
            return exits, h
        return exits[-1], h


def firstlight_brt_drift(fp_model: BRTS2MorphV2, q_model: BRTS2MorphV2, sample_tokens: mx.array, max_loops: int = 4):
    """Measure exact per-depth T=1..max_loops FP32->Q4 drift for BRT S=2."""
    per_loop = {}
    fp_h = q_h = None
    for k in range(1, max_loops + 1):
        l_fp, fp_h = fp_model(sample_tokens, n_loops=k, return_all_exits=False)
        l_q, q_h = q_model(sample_tokens, n_loops=k, return_all_exits=False)
        mx.eval(l_fp, l_q, fp_h, q_h)
        l_fp = l_fp.astype(mx.float32)
        l_q = l_q.astype(mx.float32)
        top1_agree = float(mx.mean((mx.argmax(l_fp, axis=-1) == mx.argmax(l_q, axis=-1)).astype(mx.float32)).item())
        p_fp = mx.softmax(l_fp, axis=-1)
        p_q = mx.softmax(l_q, axis=-1)
        kl = float(mx.mean(mx.sum(p_fp * (mx.log(mx.maximum(p_fp, 1e-8)) - mx.log(mx.maximum(p_q, 1e-8))), axis=-1)).item())
        per_loop[f"T={k}"] = {"top1_agreement": round(top1_agree, 4), "kl_fp_to_q": round(kl, 6)}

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


def dwq_lite_brt_polish(
    fp_teacher: BRTS2MorphV2,
    q_student: BRTS2MorphV2,
    train_toks: np.ndarray,
    steps: int = 60,
    batch_size: int = 16,
    seed: int = 777,
) -> float:
    """Exact same 60-step pure-MLX DWQ-Lite FP32 norm/gate/scalar KL polish as E11."""
    q_student.freeze()
    for name, mod in q_student.named_modules():
        if isinstance(mod, nn.RMSNorm) or "message_gate" in name:
            mod.unfreeze()
    q_student.unfreeze(keys=["smear_gate", "skip_scale"], recurse=False)
    for blk_list in (q_student.prelude, q_student.core, q_student.coda):
        for blk in blk_list:
            if blk.adaln_table is not None:
                blk.unfreeze(keys=["adaln_table"], recurse=False)
            if blk.attn.use_v0:
                blk.attn.unfreeze(keys=["v0_curr", "v0_skip"], recurse=False)
            if blk.attn.is_global_nope:
                blk.attn.unfreeze(keys=["ssmax_s", "ssmax_b"], recurse=False)

    opt = optim.AdamW(learning_rate=1.5e-3, betas=[0.9, 0.95], weight_decay=0.0, bias_correction=True)
    rng = np.random.default_rng(seed)

    def kd_loss(student, x, t_p3, t_p4):
        l3, _ = student(x, n_loops=3, return_all_exits=False)
        l4, _ = student(x, n_loops=4, return_all_exits=False)
        loss = mx.array(0.0, dtype=mx.float32)
        for logits, t_p in ((l3[:, 16:], t_p3), (l4[:, 16:], t_p4)):
            log_q = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            kl = mx.sum(t_p * (mx.log(mx.maximum(t_p, 1e-8)) - log_q), axis=-1)
            loss = loss + 0.5 * mx.mean(kl)
        return loss

    vg = nn.value_and_grad(q_student, kd_loss)
    t0 = time.perf_counter()
    for step in range(steps):
        starts = rng.integers(0, len(train_toks) - 65, size=batch_size)
        x = mx.array(train_toks[starts[:, None] + np.arange(64)].astype(np.int32))
        tl3, _ = fp_teacher(x, n_loops=3, return_all_exits=False)
        tl4, _ = fp_teacher(x, n_loops=4, return_all_exits=False)
        t_p3 = mx.stop_gradient(mx.softmax(tl3[:, 16:], axis=-1))
        t_p4 = mx.stop_gradient(mx.softmax(tl4[:, 16:], axis=-1))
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
    ap.add_argument("--out", type=str, default=str(ROOT / "morph_v2" / "results_e12_brt_s2.json"))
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
        use_causal_smear=True,
        qk_sharpness=1.15,
    )
    model = BRTS2MorphV2(cfg)
    mx.eval(model.parameters())
    params = model.parameter_count()
    print(f"[Autoresearch E12 BRT S=2] params={params:,} (delta={params - 2658589:+d}) steps={args.steps}", flush=True)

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
            print(f"  [E12 BRT-S2] step {step+1:4d}/{args.steps} | T={n_loops} | loss={float(loss.item()):.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

    train_sec = time.perf_counter() - t0
    ema.apply_to(model)
    mx.eval(model.parameters())

    fixed = {f"T={k}": score_utf8_bpb(model, test_windows, bpe, n_loops=k, prefix=16) for k in (1, 2, 3, 4)}
    q_mixed = clone_and_quantize_mixed_4bit(model, naive_all_4bit=False)
    sample_x = mx.array(test_windows[:16, :-1])
    drift_pre = firstlight_brt_drift(model, q_mixed, sample_x, max_loops=4)
    q_pre = {f"T={k}": score_utf8_bpb(q_mixed, test_windows, bpe, n_loops=k, prefix=16) for k in (3, 4)}

    dwq_sec = dwq_lite_brt_polish(model, q_mixed, train_toks, steps=args.dwq_steps, batch_size=16)
    drift_post = firstlight_brt_drift(model, q_mixed, sample_x, max_loops=4)
    q_post = {f"T={k}": score_utf8_bpb(q_mixed, test_windows, bpe, n_loops=k, prefix=16) for k in (3, 4)}
    q_ms = benchmark_batch1_latency(q_mixed, sample_x, n_loops=4)

    baseline_q4 = 2.5623
    best_fp32 = min(v["utf8_bpb"] for v in fixed.values())
    best_q4_pre = min(v["utf8_bpb"] for v in q_pre.values())
    best_q4_post = min(v["utf8_bpb"] for v in q_post.values())
    verdict = "KEEP" if best_q4_post < baseline_q4 else "DISCARD"

    res = {
        "experiment": "E12_BRT_S2_Block_Recursive_Topology",
        "params": params,
        "train_seconds": round(train_sec, 2),
        "dwq_seconds": dwq_sec,
        "baseline_main_e11": {"params": 2658589, "fp32_best_bpb": 2.5591, "q4_bpb": baseline_q4, "batch1_q4_ms": 2.617},
        "e12_fp32_fixed": fixed,
        "e12_fp32_best_bpb": best_fp32,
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
