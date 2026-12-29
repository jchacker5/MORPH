"""MORPH v2 Experiment E3: Byte-Level BPE LM (UTF-8 BPB Invariant Comparison) on M4 MLX.

Tests Scout 25 & Scout 49 recommendations directly on the pinned Tiny Shakespeare split:
- Trains a deterministic, zero-dependency Byte-Level BPE tokenizer (V=2048) on train split only
- Compares on exact tokenizer-invariant UTF-8 Bits-Per-Byte (BPB):
    * Arm A: Iso-param non-looped flat (T=1)
    * Arm B: MORPH v2 Mixed-K (1 + 2xT + 1, d=256, d_ff=512, GQA 4Q/2KV, ~2.1M params)
- Verifies monotonic UTF-8 BPB improvement across T=1..4
- Verifies Stage-2 Zero-LM-Head State-Delta + Cosine Adaptive Halting (no per-loop lm_head!)
- Verifies 4-Bit Mixed-Precision MLX retention + FirstLight drift + M4 batch-1 latency + BPE generation
"""
from __future__ import annotations

import argparse
from collections import Counter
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

from lm.prepare import split_data  # noqa: E402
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


class FastByteBPE:
    """Deterministic zero-dependency Byte-Level BPE tokenizer."""

    def __init__(self, merges: list[tuple[int, int, int]]):
        self.merges = merges
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for a, b, new_id in merges:
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]
        self.vocab_size = 256 + len(merges)

    @classmethod
    def train(cls, raw_bytes: np.ndarray, vocab_size: int = 1024, sample_bytes: int = 120_000) -> "FastByteBPE":
        ids = raw_bytes[:sample_bytes].astype(np.int32).tolist()
        merges: list[tuple[int, int, int]] = []
        n_merges = max(0, vocab_size - 256)
        for step in range(n_merges):
            pairs = Counter(zip(ids, ids[1:]))
            if not pairs:
                break
            (a, b), count = pairs.most_common(1)[0]
            if count < 4:
                break
            new_id = 256 + step
            merges.append((a, b, new_id))
            out = []
            i = 0
            n = len(ids)
            while i < n:
                if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return cls(merges)

    def encode(self, raw_bytes: np.ndarray | bytes) -> np.ndarray:
        ids = list(raw_bytes) if isinstance(raw_bytes, (bytes, bytearray)) else raw_bytes.astype(np.int32).tolist()
        for a, b, new_id in self.merges:
            out = []
            i = 0
            n = len(ids)
            while i < n:
                if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return np.asarray(ids, dtype=np.int32)

    def decode(self, token_ids: list[int] | np.ndarray) -> str:
        return b"".join(self.vocab[int(t)] for t in token_ids).decode("utf-8", errors="replace")


def make_eval_windows(tokens: np.ndarray, window: int = 64, prefix: int = 16) -> np.ndarray:
    starts = np.arange(0, len(tokens) - window - 1, window - prefix)
    return tokens[starts[:, None] + np.arange(window + 1)].astype(np.int32)


def score_utf8_bpb(model: MorphV2, windows: np.ndarray, bpe: FastByteBPE, n_loops: int, prefix: int = 16, batch_size: int = 64) -> dict:
    total_nll = 0.0
    total_tokens = 0
    total_utf8_bytes = 0
    for i in range(0, len(windows), batch_size):
        rows = windows[i : i + batch_size]
        x = mx.array(rows[:, :-1])
        y = mx.array(rows[:, prefix + 1 :])
        logits, _ = model(x, n_loops=n_loops, return_all_exits=False)
        ce = nn.losses.cross_entropy(logits[:, prefix:], y, reduction="sum")
        total_nll += float(ce.item())
        scored = rows[:, prefix + 1 :]
        total_tokens += scored.size
        for tid in scored.ravel():
            total_utf8_bytes += len(bpe.vocab[int(tid)])
    ppl = math.exp(total_nll / max(1, total_tokens))
    utf8_bpb = total_nll / (max(1, total_utf8_bytes) * math.log(2.0))
    return {"utf8_bpb": round(utf8_bpb, 4), "token_ppl": round(ppl, 2)}


def score_adaptive_state_delta(
    model: MorphV2,
    windows: np.ndarray,
    bpe: FastByteBPE,
    max_loops: int = 4,
    threshold: float = 0.28,
    cos_threshold: float = 0.06,
    prefix: int = 16,
    batch_size: int = 64,
) -> dict:
    total_nll = 0.0
    total_tokens = 0
    total_utf8_bytes = 0
    all_depths = []
    for i in range(0, len(windows), batch_size):
        rows = windows[i : i + batch_size]
        x = mx.array(rows[:, :-1])
        y = mx.array(rows[:, prefix + 1 :])
        logits, depths = model.infer_adaptive(
            x,
            max_loops=max_loops,
            min_loops=2,
            mode="state_delta",
            threshold=threshold,
            cos_threshold=cos_threshold,
            prefix=prefix,
        )
        ce = nn.losses.cross_entropy(logits[:, prefix:], y, reduction="sum")
        total_nll += float(ce.item())
        scored = rows[:, prefix + 1 :]
        total_tokens += scored.size
        for tid in scored.ravel():
            total_utf8_bytes += len(bpe.vocab[int(tid)])
        all_depths.extend(depths.tolist())
    hist = np.bincount(np.asarray(all_depths), minlength=max_loops + 1)[1:].tolist()
    return {
        "utf8_bpb": round(total_nll / (max(1, total_utf8_bytes) * math.log(2.0)), 4),
        "token_ppl": round(math.exp(total_nll / max(1, total_tokens)), 2),
        "mean_depth": round(float(np.mean(all_depths)), 3),
        "std_depth": round(float(np.std(all_depths)), 3),
        "histogram": hist,
    }


def generate_bpe(model: MorphV2, bpe: FastByteBPE, prompt: str, n_tokens: int = 48, n_loops: int = 4, window: int = 64, temp: float = 0.75, seed: int = 73) -> str:
    rng = np.random.default_rng(seed)
    buf = bpe.encode(prompt.encode("utf-8")).tolist()
    for _ in range(n_tokens):
        x = mx.array([buf[-window:]], dtype=mx.int32)
        logits, _ = model(x, n_loops=n_loops, return_all_exits=False)
        nl = np.asarray(logits[0, -1].astype(mx.float32)) / max(temp, 1e-4)
        nl = nl - nl.max()
        p = np.exp(nl)
        p /= p.sum()
        buf.append(int(rng.choice(bpe.vocab_size, p=p)))
    return bpe.decode(buf)


def train_arm(mode: str, train_toks: np.ndarray, vocab_size: int, steps: int, batch_size: int, window: int, prefix: int, seed: int):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    cfg = MorphV2Config(
        vocab_size=vocab_size,
        d_model=256,
        d_ff=512,
        n_heads=4,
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
    print(f"[MORPH v2 E3 BPE-LM arm={mode}] V={vocab_size} params={params:,} steps={steps} B={batch_size}", flush=True)

    opt = HybridNorMuonAdamW(muon_lr=0.015, adam_lr=3e-3, wd_prelude_coda=0.10, wd_core=0.05, grad_clip=1.0)
    ema = WeightEMA(model, decay=0.994)

    def loss_fn(m, rows, n_loops):
        return fixed_prior_multi_step_loss(
            m, rows[:, :-1], rows[:, prefix + 1 :], n_loops=n_loops, prefix=prefix, alpha_depth=0.5, k_bwd=4
        )

    value_and_grad = nn.value_and_grad(model, loss_fn)
    t0 = time.perf_counter()
    for step in range(steps):
        starts = rng.integers(0, len(train_toks) - window - 1, size=batch_size)
        rows = mx.array(train_toks[starts[:, None] + np.arange(window + 1)].astype(np.int32))
        n_loops = sample_mixed_k(rng, max_train_loops=4, tail_max=4) if mode == "mixed_k" else 1
        loss, grads = value_and_grad(model, rows, n_loops)
        opt.update(model, grads, lr_mult=wsd_lr_mult(step, steps, warmup_frac=0.06, cooldown_frac=0.18))
        ema.update(model)
        mx.eval(loss, model.parameters(), opt.state, ema.shadow)
        if (step + 1) % 250 == 0 or step == 0:
            print(f"  [{mode}] step {step+1:4d}/{steps} | T={n_loops} | loss={float(loss.item()):.4f} | elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    train_sec = time.perf_counter() - t0
    ema.apply_to(model)
    mx.eval(model.parameters())
    return model, {"params": params, "steps": steps, "train_seconds": round(train_sec, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-size", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--prefix", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default=str(ROOT / "morph_v2" / "results_e3_bpe.json"))
    args = ap.parse_args()

    train_raw = split_data("train")
    test_raw = split_data("test")
    t_bpe = time.perf_counter()
    bpe = FastByteBPE.train(train_raw, vocab_size=args.vocab_size)
    train_toks = bpe.encode(train_raw)
    test_toks = bpe.encode(test_raw)
    compression = len(train_raw) / len(train_toks)
    print(f"[BPE] V={bpe.vocab_size} bytes/tok={compression:.2f} train_toks={len(train_toks):,} test_toks={len(test_toks):,} ({time.perf_counter()-t_bpe:.1f}s)", flush=True)

    test_windows = make_eval_windows(test_toks, window=args.window, prefix=args.prefix)

    m_flat, info_flat = train_arm("flat_t1", train_toks, bpe.vocab_size, args.steps, args.batch, args.window, args.prefix, args.seed)
    flat_eval = score_utf8_bpb(m_flat, test_windows, bpe, n_loops=1, prefix=args.prefix)

    m_loop, info_loop = train_arm("mixed_k", train_toks, bpe.vocab_size, args.steps, args.batch, args.window, args.prefix, args.seed)
    loop_eval = {f"T={k}": score_utf8_bpb(m_loop, test_windows, bpe, n_loops=k, prefix=args.prefix) for k in (1, 2, 3, 4)}
    adapt_eval = score_adaptive_state_delta(m_loop, test_windows, bpe, max_loops=4, prefix=args.prefix)

    q_mixed = clone_and_quantize_mixed_4bit(m_loop, naive_all_4bit=False)
    sample_x = mx.array(test_windows[:16, :-1])
    drift = firstlight_loop_drift(m_loop, q_mixed, sample_x, max_loops=4)
    q_eval_t4 = score_utf8_bpb(q_mixed, test_windows, bpe, n_loops=4, prefix=args.prefix)
    q_adapt = score_adaptive_state_delta(q_mixed, test_windows, bpe, max_loops=4, threshold=0.30, cos_threshold=0.07, prefix=args.prefix)

    fp_ms = benchmark_batch1_latency(m_loop, sample_x, n_loops=4)
    q_ms = benchmark_batch1_latency(q_mixed, sample_x, n_loops=4)
    sample_txt = generate_bpe(q_mixed, bpe, "KING HENRY:\n", n_tokens=48, n_loops=4, window=args.window)

    results = {
        "experiment": "E3_ByteLevel_BPE_LM",
        "vocab_size": bpe.vocab_size,
        "bytes_per_token": round(compression, 3),
        "test_windows": int(len(test_windows)),
        "arm_flat_t1": {**info_flat, **flat_eval},
        "arm_morph_v2_mixed_k": {**info_loop, "fixed": loop_eval, "adaptive_state_delta": adapt_eval},
        "q4_mixed_mlx": {
            "T=4": q_eval_t4,
            "adaptive_state_delta": q_adapt,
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
