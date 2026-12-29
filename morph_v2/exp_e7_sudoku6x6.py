"""MORPH v2 Experiment E7: Unseen 6x6 Sudoku Constraint Solver (28.2M Board Space — Zero Memorization).

Why 6x6 Sudoku (36 cells, digits 1..6, 2x3 boxes)?
- 28,200,960 valid boards -> mathematically impossible to memorize in 1.2M parameters.
- Requires multi-step constraint propagation (naked singles, hidden singles, box-line intersections)
  where flat Transformers fail and iterative TRM-style MORPH v2 loops converge cleanly!
- Compares Iso-Param Flat (T=1) vs MORPH v2 + TRM Iterative Answer Feedback (T=1..8)
  on strictly unique-solution unseen 6x6 puzzles in both FP32 and 4-Bit Mixed-Precision MLX.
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


# ---------------------------------------------------------------------------
# Fast 6x6 Sudoku Generator & Uniqueness Verifier (2x3 boxes, digits 1..6)
# ---------------------------------------------------------------------------
PEERS_6 = []
for _pos in range(36):
    _r, _c = divmod(_pos, 6)
    _br, _bc = (_r // 2) * 2, (_c // 3) * 3
    _p = set()
    for _i in range(6):
        _p.add(_r * 6 + _i)
        _p.add(_i * 6 + _c)
    for _dr in range(2):
        for _dc in range(3):
            _p.add((_br + _dr) * 6 + (_bc + _dc))
    _p.discard(_pos)
    PEERS_6.append(tuple(sorted(_p)))


def count_solutions_6x6(grid: list[int], limit: int = 2) -> int:
    """MRV backtracking solver returning exact solution count capped at `limit`."""
    best_pos = -1
    best_cands = None
    for pos in range(36):
        if grid[pos] != 0:
            continue
        used = 0
        for peer in PEERS_6[pos]:
            v = grid[peer]
            if v:
                used |= 1 << v
        cands = [v for v in range(1, 7) if not (used & (1 << v))]
        if not cands:
            return 0
        if best_cands is None or len(cands) < len(best_cands):
            best_pos = pos
            best_cands = cands
            if len(cands) == 1:
                break
    if best_pos == -1:
        return 1
    total = 0
    for v in best_cands:
        grid[best_pos] = v
        total += count_solutions_6x6(grid, limit - total)
        grid[best_pos] = 0
        if total >= limit:
            return total
    return total


def random_solved_6x6(rng: np.random.Generator) -> np.ndarray:
    """Generate a random valid 6x6 board via randomized backtracking."""
    grid = [0] * 36

    def fill(pos: int) -> bool:
        if pos == 36:
            return True
        used = {grid[p] for p in PEERS_6[pos] if grid[p] != 0}
        cands = [v for v in range(1, 7) if v not in used]
        rng.shuffle(cands)
        for v in cands:
            grid[pos] = v
            if fill(pos + 1):
                return True
            grid[pos] = 0
        return False

    fill(0)
    return np.asarray(grid, dtype=np.int32)


def make_unique_6x6_dataset(rng: np.random.Generator, count: int, min_blanks: int = 16, max_blanks: int = 22):
    puzs = np.empty((count, 36), dtype=np.int32)
    sols = np.empty((count, 36), dtype=np.int32)
    for i in range(count):
        sol = random_solved_6x6(rng)
        puz = sol.tolist()
        target = int(rng.integers(min_blanks, max_blanks + 1))
        order = rng.permutation(36).tolist()
        blanks = 0
        for pos in order:
            if blanks >= target:
                break
            saved = puz[pos]
            puz[pos] = 0
            if count_solutions_6x6(puz, limit=2) == 1:
                blanks += 1
            else:
                puz[pos] = saved
        puzs[i] = puz
        sols[i] = sol
    return puzs, sols


def is_valid_6x6(board: np.ndarray) -> bool:
    g = board.reshape(6, 6)
    target = {1, 2, 3, 4, 5, 6}
    for i in range(6):
        if set(g[i].tolist()) != target or set(g[:, i].tolist()) != target:
            return False
    for br in (0, 2, 4):
        for bc in (0, 3):
            if set(g[br : br + 2, bc : bc + 3].ravel().tolist()) != target:
                return False
    return True


class TRMSudoku6x6(MorphV2):
    """Bidirectional MorphV2 + 2D Row/Col/Box Embeddings + TRM Iterative Answer Feedback."""

    def __init__(self, cfg: MorphV2Config):
        super().__init__(cfg)
        self.cell_pos = mx.random.normal((1, 36, cfg.d_model), scale=0.02)
        self.ans_feedback = nn.Linear(cfg.vocab_size, cfg.d_model, bias=False)
        self.ans_feedback.weight = mx.zeros_like(self.ans_feedback.weight)

    def forward_prelude(self, tokens: mx.array):
        h = self.embed_norm(self.embed_tokens(tokens) * (self.cfg.d_model ** 0.5) + self.cell_pos)
        v0 = None
        for i, blk in enumerate(self.prelude):
            if i == 0 and self.cfg.use_v0_residual:
                h, v0 = blk(h, v0=None, visit_idx=0, return_v=True)
            else:
                h = blk(h, v0=v0, visit_idx=0)
        return h, v0

    def __call__(self, tokens: mx.array, n_loops: int, return_all_exits: bool = False, k_bwd: int = 4):
        e, v0 = self.forward_prelude(tokens)
        h = e
        summaries = [e]
        exits = []
        detach_before = max(0, n_loops - k_bwd)
        prev_probs = None

        for t in range(n_loops):
            if t == detach_before and detach_before > 0:
                h = mx.stop_gradient(h)
                summaries = [mx.stop_gradient(s) for s in summaries]
                if prev_probs is not None:
                    prev_probs = mx.stop_gradient(prev_probs)
            if prev_probs is not None:
                h = h + self.ans_feedback(prev_probs.astype(h.dtype))
            h, summaries = self.forward_core_step(h, e, v0, summaries, step_idx=t)
            logits = self._decode_coda(h, e, v0)
            prev_probs = mx.softmax(logits, axis=-1)
            if return_all_exits or t == n_loops - 1:
                exits.append(logits)

        if return_all_exits:
            return exits, h
        return exits[-1], h


def eval_6x6(model: MorphV2, puz: np.ndarray, sol: np.ndarray, n_loops: int, batch_size: int = 64) -> dict:
    preds_all = []
    for i in range(0, len(puz), batch_size):
        logits, _ = model(mx.array(puz[i : i + batch_size]), n_loops=n_loops, return_all_exits=False)
        preds_all.append(np.asarray(mx.argmax(logits, axis=-1)))
    preds = np.concatenate(preds_all, axis=0)
    filled = np.where(puz > 0, puz, preds)
    blank_mask = puz == 0
    return {
        "blank_cell_acc": round(float(np.mean(preds[blank_mask] == sol[blank_mask])) * 100.0, 2),
        "exact_board_acc": round(float(np.mean(np.all(filled == sol, axis=-1))) * 100.0, 2),
        "valid_sudoku_acc": round(float(np.mean([is_valid_6x6(b) for b in filled])) * 100.0, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-pool", type=int, default=6000)
    ap.add_argument("--test-size", type=int, default=512)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default=str(ROOT / "morph_v2" / "results_e7_sudoku6x6.json"))
    args = ap.parse_args()

    t_gen = time.perf_counter()
    train_puz, train_sol = make_unique_6x6_dataset(np.random.default_rng(101), args.train_pool, min_blanks=15, max_blanks=21)
    test_puz, test_sol = make_unique_6x6_dataset(np.random.default_rng(2026), args.test_size, min_blanks=15, max_blanks=21)
    mean_blanks = float(np.mean(test_puz == 0) * 36.0)
    print(f"[E7 6x6 Sudoku] generated train={args.train_pool} test={args.test_size} mean_blanks={mean_blanks:.2f}/36 in {time.perf_counter()-t_gen:.1f}s", flush=True)

    results = {"experiment": "E7_Unseen_6x6_Sudoku_TRM", "train_pool": args.train_pool, "test_size": args.test_size, "mean_blanks": round(mean_blanks, 2)}

    for arm in ("flat_t1", "trm_looped"):
        mx.random.seed(args.seed)
        rng = np.random.default_rng(args.seed)
        cfg = MorphV2Config(
            vocab_size=7,  # 0=blank, 1..6=digits
            d_model=256,
            d_ff=512,
            n_heads=4,
            n_kv_heads=2,
            n_prelude=1,
            n_core=2,
            n_coda=1,
            max_loops=6 if arm == "trm_looped" else 1,
            mean_loops=3.5 if arm == "trm_looped" else 1.0,
            all_nope=True,
            tie_loop_norms=True,
            use_message_gate=(arm == "trm_looped"),
            use_v0_residual=True,
            use_situ_glu=True,
            gate_rank=32,
            z_loss_weight=1e-4,
            tie_embeddings=False,
            causal=False,
            num_classes=None,
        )
        model = TRMSudoku6x6(cfg)
        mx.eval(model.parameters())
        params = model.parameter_count()
        print(f"[E7 {arm}] params={params:,} steps={args.steps} B={args.batch}", flush=True)

        opt = HybridNorMuonAdamW(muon_lr=0.015, adam_lr=3e-3, wd_prelude_coda=0.05, wd_core=0.02, grad_clip=1.0)
        ema = WeightEMA(model, decay=0.995)

        def loss_fn(m, puz, sol, n_loops):
            return fixed_prior_multi_step_loss(m, puz, sol, n_loops=n_loops, prefix=0, alpha_depth=0.6, k_bwd=4)

        vg = nn.value_and_grad(model, loss_fn)
        t0 = time.perf_counter()
        for step in range(args.steps):
            idx = rng.integers(0, len(train_puz), size=args.batch)
            n_loops = sample_mixed_k(rng, max_train_loops=6, tail_max=6) if arm == "trm_looped" else 1
            loss, grads = vg(model, mx.array(train_puz[idx]), mx.array(train_sol[idx]), n_loops)
            opt.update(model, grads, lr_mult=wsd_lr_mult(step, args.steps, warmup_frac=0.06, cooldown_frac=0.20))
            ema.update(model)
            mx.eval(loss, model.parameters(), opt.state, ema.shadow)
            if (step + 1) % 400 == 0 or step == 0:
                print(f"  [{arm}] step {step+1:4d}/{args.steps} | T={n_loops} | loss={float(loss.item()):.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

        train_sec = time.perf_counter() - t0
        ema.apply_to(model)
        mx.eval(model.parameters())

        if arm == "flat_t1":
            results["flat_t1"] = {
                "params": params,
                "train_seconds": round(train_sec, 2),
                "eval_T1": eval_6x6(model, test_puz, test_sol, n_loops=1),
            }
        else:
            by_depth = {f"T={k}": eval_6x6(model, test_puz, test_sol, n_loops=k) for k in (1, 2, 4, 6, 8, 12)}
            q_mixed = clone_and_quantize_mixed_4bit(model, naive_all_4bit=False)
            drift = firstlight_loop_drift(model, q_mixed, mx.array(test_puz[:32]), max_loops=6)
            q_t6 = eval_6x6(q_mixed, test_puz, test_sol, n_loops=6)
            q_t8 = eval_6x6(q_mixed, test_puz, test_sol, n_loops=8)
            fp_ms = benchmark_batch1_latency(model, mx.array(test_puz[:1]), n_loops=6)
            q_ms = benchmark_batch1_latency(q_mixed, mx.array(test_puz[:1]), n_loops=6)
            results["trm_looped"] = {
                "params": params,
                "train_seconds": round(train_sec, 2),
                "fp32_by_depth": by_depth,
                "q4_mixed_T6": q_t6,
                "q4_mixed_T8": q_t8,
                "firstlight_drift": drift,
                "batch1_T6_ms": {"fp32": round(fp_ms, 3), "q4_mixed": round(q_ms, 3)},
            }

    Path(args.out).write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
