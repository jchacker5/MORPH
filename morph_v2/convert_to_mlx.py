"""Convert a Colab PyTorch MORPH v2 checkpoint to Loop-Aware Mixed-Precision 4-Bit MLX.

Loads `model.safetensors` + `config.json` from Colab Track A, maps weights into `MorphV2`,
applies `morph_v2_quant_predicate` (4-bit affine g=64 core/FFN, 8-bit g=64 v/o/embed/head,
FP32 MessageGate/norms/scalars), runs the FirstLight loop-drift audit, and saves a ready-to-run
4-bit MLX checkpoint for Apple M4 (32 GB).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import mlx.core as mx
from mlx.utils import tree_unflatten

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from morph_v2.arch import MorphV2, MorphV2Config  # noqa: E402
from morph_v2.quant import (  # noqa: E402
    benchmark_batch1_latency,
    clone_and_quantize_loop_awq,
    clone_and_quantize_mixed_4bit,
    firstlight_loop_drift,
    model_memory_bytes,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=str, required=True, help="Directory with model.safetensors & config.json")
    ap.add_argument("--out-dir", type=str, required=True, help="Output directory for 4-bit MLX weights")
    ap.add_argument("--loop-awq", action="store_true", help="Run E14 LoopAWQ trajectory calibration before 4-bit quantization")
    args = ap.parse_args()

    ckpt_dir = Path(args.ckpt_dir)
    raw_cfg = json.loads((ckpt_dir / "config.json").read_text())
    cfg = MorphV2Config(
        vocab_size=raw_cfg["vocab_size"],
        d_model=raw_cfg["d_model"],
        d_ff=raw_cfg["d_ff"],
        n_heads=raw_cfg["n_heads"],
        n_kv_heads=raw_cfg["n_kv_heads"],
        n_prelude=raw_cfg["n_prelude"],
        n_core=raw_cfg["n_core"],
        n_coda=raw_cfg["n_coda"],
        max_loops=raw_cfg.get("max_loops", 4),
        mean_loops=raw_cfg.get("mean_loops", 2.5),
        rope_theta=raw_cfg.get("rope_theta", 100_000.0),
        rope_fraction=raw_cfg.get("rope_fraction", 0.75),
        gate_rank=raw_cfg.get("gate_rank", 48),
        tie_embeddings=False,
    )
    model = MorphV2(cfg)
    weights = mx.load(str(ckpt_dir / "model.safetensors"))
    model.update(tree_unflatten(list(weights.items())))
    mx.eval(model.parameters())

    sample = mx.random.randint(0, cfg.vocab_size, (2, 64))
    awq_stats = None
    if args.loop_awq:
        qmodel, awq_stats = clone_and_quantize_loop_awq(model, [sample], n_loops=cfg.max_loops)
    else:
        qmodel = clone_and_quantize_mixed_4bit(model, naive_all_4bit=False)
    drift = firstlight_loop_drift(model, qmodel, sample, max_loops=cfg.max_loops)
    q_ms = benchmark_batch1_latency(qmodel, sample, n_loops=cfg.max_loops)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    qmodel.save_weights(str(out_dir / "model_q4_mixed.safetensors"))
    (out_dir / "config.json").write_text(json.dumps(raw_cfg, indent=2) + "\n")
    report = {
        "fp_mb": round(model_memory_bytes(model) / (1024**2), 2),
        "q4_mixed_mb": round(model_memory_bytes(qmodel) / (1024**2), 2),
        "batch1_W64_ms": round(q_ms, 3),
        "firstlight_drift": drift,
        "loop_awq": awq_stats,
    }
    (out_dir / "quant_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
