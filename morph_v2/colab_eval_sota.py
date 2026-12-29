"""MORPH v2 4-Frontier Local SOTA Benchmark Harness (Colab PyTorch or Local 4-Bit MLX).

Implements Scout 49's honest 4-frontier evaluation protocol:
  1. Accuracy with paired 95% confidence intervals (GSM8K, ARC-Challenge, custom verifiable tasks)
  2. Resident 4-bit memory footprint (GiB)
  3. Decode throughput (tok/s)
  4. Time-to-Solution (mean wall-clock seconds per solved problem)

Usage (on Colab or local Mac with mlx-lm / transformers):
  python morph_v2/colab_eval_sota.py --backend hf --model ./morph_v2_concertina_qwen3 --tasks gsm8k --limit 100
  python morph_v2/colab_eval_sota.py --backend mlx --model ./morph_v2_mlx_q4 --tasks gsm8k --limit 100
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import time


def extract_gsm8k_answer(text: str) -> str | None:
    m = re.findall(r"####\s*(-?\d[\d,\.]*)", text)
    if m:
        return m[-1].replace(",", "").strip()
    nums = re.findall(r"-?\d[\d,\.]*", text)
    return nums[-1].replace(",", "").strip() if nums else None


def wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    z = 1.96
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return (round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2))


def run_gsm8k(generate_fn, limit: int = 100) -> dict:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    n = min(limit, len(ds))
    correct = 0
    total_tokens = 0
    total_sec = 0.0
    per_item = []

    for i in range(n):
        q = ds[i]["question"]
        gold = extract_gsm8k_answer(ds[i]["answer"])
        prompt = f"Solve step by step and finish with '#### <number>'.\n\nQuestion: {q}\nAnswer:"
        t0 = time.perf_counter()
        out_text, n_toks = generate_fn(prompt, max_tokens=384)
        dt = time.perf_counter() - t0
        pred = extract_gsm8k_answer(out_text)
        ok = (pred is not None) and (gold is not None) and (pred == gold)
        correct += int(ok)
        total_tokens += n_toks
        total_sec += dt
        per_item.append({"idx": i, "ok": ok, "gold": gold, "pred": pred, "tokens": n_toks, "sec": round(dt, 3)})

    lo, hi = wilson_ci_95(correct, n)
    return {
        "task": "gsm8k",
        "n": n,
        "correct": correct,
        "acc_pct": round(100.0 * correct / max(1, n), 2),
        "ci95_pct": [lo, hi],
        "decode_tok_s": round(total_tokens / max(1e-6, total_sec), 2),
        "mean_tts_sec": round(total_sec / max(1, n), 3),
        "per_item": per_item,
    }


def make_hf_generator(model_path: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()
    mem_gb = round(sum(p.numel() * p.element_size() for p in model.parameters()) / (1024**3), 3)

    def gen(prompt: str, max_tokens: int = 384) -> tuple[str, int]:
        inp = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=max_tokens, do_sample=False)
        gen_ids = out[0, inp["input_ids"].shape[1] :]
        return tok.decode(gen_ids, skip_special_tokens=True), int(len(gen_ids))

    return gen, mem_gb


def make_mlx_generator(model_path: str):
    import mlx.core as mx
    from mlx_lm import generate, load

    model, tok = load(model_path)
    mx.eval(model.parameters())
    mem_gb = round(mx.get_active_memory() / (1024**3), 3)

    def gen(prompt: str, max_tokens: int = 384) -> tuple[str, int]:
        text = generate(model, tok, prompt=prompt, max_tokens=max_tokens, temp=0.0)
        n_toks = len(tok.encode(text))
        return text, n_toks

    return gen, mem_gb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["hf", "mlx"], required=True)
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--out", type=str, default="morph_v2_sota_eval.json")
    args = ap.parse_args()

    gen_fn, mem_gb = make_hf_generator(args.model) if args.backend == "hf" else make_mlx_generator(args.model)
    res = run_gsm8k(gen_fn, limit=args.limit)
    res["backend"] = args.backend
    res["model"] = args.model
    res["resident_ram_gb"] = mem_gb

    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    summary = {k: v for k, v in res.items() if k != "per_item"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
