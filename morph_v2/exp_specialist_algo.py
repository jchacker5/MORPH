"""MORPH v2 Experiment E5: Hard Verifiable Algorithmic Specialist (4x4 Sudoku + S5 Group Tracking).

Tests MORPH v2's looped core on two classic non-trivial algorithmic tasks where depth/recursion
directly unlocks exact constraint satisfaction and non-solvable group composition:
  1. 4x4 Sudoku Iterative Constraint Solver (TRM-style deep supervision):
     - Given a masked 4x4 Sudoku puzzle (16 tokens, 0=blank, 1..4=digits), predict all 16 cells.
     - Compares Flat (T=1) vs MORPH v2 Looped (T=1..6, test T=1..8) in FP32 and 4-Bit MLX.
  2. Non-Solvable S5 Group Word Problem (NC^1-complete state tracking, 120 states):
     - Given a sequence of S5 generators (swaps/cycles), predict the final composed permutation.
     - Compares Flat (T=1) vs MORPH v2 Looped (T=1..6) in FP32 and 4-Bit MLX.
"""
from __future__ import annotations

import argparse
from itertools import permutations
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
# Task 1: 4x4 Sudoku Generator (all 288 valid boards, masked with 6-10 blanks)
# ---------------------------------------------------------------------------
def build_all_4x4_sudokus() -> np.ndarray:
    """Enumerate all 288 valid 4x4 Sudoku solutions (values 1..4)."""
    boards = []
    grid = [0] * 16

    def valid(pos: int, val: int) -> bool:
        r, c = divmod(pos, 4)
        for i in range(4):
            if grid[r * 4 + i] == val or grid[i * 4 + c] == val:
                return False
        br, bc = (r // 2) * 2, (c // 2) * 2
        for dr in range(2):
            for dc in range(2):
                if grid[(br + dr) * 4 + (bc + dc)] == val:
                    return False
        return True

    def solve(pos: int):
        if pos == 16:
            boards.append(grid.copy())
            return
        for v in range(1, 5):
            if valid(pos, v):
                grid[pos] = v
                solve(pos + 1)
                grid[pos] = 0

    solve(0)
    return np.asarray(boards, dtype=np.int32)


def sample_sudoku_batch(rng: np.random.Generator, boards: np.ndarray, batch_size: int, n_blanks: tuple[int, int] = (7, 10)):
    """Return (puzzle_tokens [B, 16], solution_targets [B, 16]) where 0=blank, 1..4=digits."""
    idx = rng.integers(0, len(boards), size=batch_size)
    sol = boards[idx].copy()
    puz = sol.copy()
    for i in range(batch_size):
        k = int(rng.integers(n_blanks[0], n_blanks[1] + 1))
        mask_pos = rng.choice(16, size=k, replace=False)
        puz[i, mask_pos] = 0
    return puz, sol


def is_valid_4x4_sudoku(board: np.ndarray) -> bool:
    g = board.reshape(4, 4)
    target = {1, 2, 3, 4}
    for i in range(4):
        if set(g[i].tolist()) != target or set(g[:, i].tolist()) != target:
            return False
    for br in (0, 2):
        for bc in (0, 2):
            if set(g[br : br + 2, bc : bc + 2].ravel().tolist()) != target:
                return False
    return True


class BidirectionalMorphSudoku(MorphV2):
    """Non-causal (bidirectional) MorphV2 for grid constraint satisfaction."""

    def __init__(self, cfg: MorphV2Config):
        super().__init__(cfg)
        # Learnable 2D position embeddings for the 16 grid cells
        self.cell_pos = mx.random.normal((1, 16, cfg.d_model), scale=0.02)

    def forward_prelude(self, tokens: mx.array):
        h = self.embed_norm(self.embed_tokens(tokens) * (self.cfg.d_model ** 0.5) + self.cell_pos)
        v0 = None
        for i, blk in enumerate(self.prelude):
            if i == 0 and self.cfg.use_v0_residual:
                h, v0 = blk(h, v0=None, visit_idx=0, return_v=True)
            else:
                h = blk(h, v0=v0, visit_idx=0)
        return h, v0


def eval_sudoku(model: MorphV2, test_puz: np.ndarray, test_sol: np.ndarray, n_loops: int) -> dict:
    logits, _ = model(mx.array(test_puz), n_loops=n_loops, return_all_exits=False)
    preds = np.asarray(mx.argmax(logits, axis=-1))  # (N, 16)
    # Keep given clues intact when checking valid board completion
    filled = np.where(test_puz > 0, test_puz, preds)
    blank_mask = test_puz == 0
    cell_acc = float(np.mean(preds[blank_mask] == test_sol[blank_mask])) * 100.0
    exact_board = float(np.mean(np.all(filled == test_sol, axis=-1))) * 100.0
    valid_board = float(np.mean([is_valid_4x4_sudoku(b) for b in filled])) * 100.0
    return {
        "blank_cell_acc": round(cell_acc, 2),
        "exact_match_acc": round(exact_board, 2),
        "valid_sudoku_acc": round(valid_board, 2),
    }


def run_sudoku_experiment(steps: int = 1200, batch_size: int = 64, seed: int = 42) -> dict:
    all_boards = build_all_4x4_sudokus()
    rng_split = np.random.default_rng(1337)
    perm = rng_split.permutation(len(all_boards))
    # Strict board-level disjoint split: 220 train boards, 68 held-out test boards!
    train_boards = all_boards[perm[:220]]
    test_boards = all_boards[perm[220:]]

    test_rng = np.random.default_rng(2026)
    test_puz, test_sol = sample_sudoku_batch(test_rng, test_boards, batch_size=512, n_blanks=(7, 10))

    results = {"train_boards": len(train_boards), "test_boards": len(test_boards), "test_puzzles": 512}
    for arm in ("flat_t1", "looped_mixed_k"):
        mx.random.seed(seed)
        rng = np.random.default_rng(seed)
        cfg = MorphV2Config(
            vocab_size=5,  # 0=blank, 1..4=digits
            d_model=128,
            d_ff=256,
            n_heads=2,
            n_kv_heads=2,
            n_prelude=1,
            n_core=2,
            n_coda=1,
            max_loops=6 if arm == "looped_mixed_k" else 1,
            mean_loops=3.5 if arm == "looped_mixed_k" else 1.0,
            all_nope=True,
            tie_loop_norms=True,
            use_message_gate=(arm == "looped_mixed_k"),
            use_v0_residual=True,
            use_situ_glu=True,
            gate_rank=16,
            z_loss_weight=1e-4,
            tie_embeddings=False,
            causal=False,
            num_classes=None,
        )
        model = BidirectionalMorphSudoku(cfg)
        mx.eval(model.parameters())
        opt = HybridNorMuonAdamW(muon_lr=0.015, adam_lr=3e-3, wd_prelude_coda=0.05, wd_core=0.02, grad_clip=1.0)
        ema = WeightEMA(model, decay=0.995)

        def loss_fn(m, puz, sol, n_loops):
            return fixed_prior_multi_step_loss(m, puz, sol, n_loops=n_loops, prefix=0, alpha_depth=0.6, k_bwd=4)

        vg = nn.value_and_grad(model, loss_fn)
        t0 = time.perf_counter()
        for step in range(steps):
            puz, sol = sample_sudoku_batch(rng, train_boards, batch_size, n_blanks=(6, 10))
            n_loops = sample_mixed_k(rng, max_train_loops=6, tail_max=6) if arm == "looped_mixed_k" else 1
            loss, grads = vg(model, mx.array(puz), mx.array(sol), n_loops)
            opt.update(model, grads, lr_mult=wsd_lr_mult(step, steps, warmup_frac=0.08, cooldown_frac=0.20))
            ema.update(model)
            mx.eval(loss, model.parameters(), opt.state, ema.shadow)
            if (step + 1) % 300 == 0 or step == 0:
                print(f"  [Sudoku {arm}] step {step+1:4d}/{steps} | T={n_loops} | loss={float(loss.item()):.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

        train_sec = time.perf_counter() - t0
        ema.apply_to(model)
        mx.eval(model.parameters())

        if arm == "flat_t1":
            results["flat_t1"] = {
                "params": model.parameter_count(),
                "train_seconds": round(train_sec, 2),
                "eval_T1": eval_sudoku(model, test_puz, test_sol, n_loops=1),
            }
        else:
            fixed_eval = {f"T={k}": eval_sudoku(model, test_puz, test_sol, n_loops=k) for k in (1, 2, 4, 6, 8)}
            q_mixed = clone_and_quantize_mixed_4bit(model, naive_all_4bit=False)
            drift = firstlight_loop_drift(model, q_mixed, mx.array(test_puz[:32]), max_loops=6)
            q_eval_t6 = eval_sudoku(q_mixed, test_puz, test_sol, n_loops=6)
            q_ms = benchmark_batch1_latency(q_mixed, mx.array(test_puz[:1]), n_loops=6)
            fp_ms = benchmark_batch1_latency(model, mx.array(test_puz[:1]), n_loops=6)
            results["looped_mixed_k"] = {
                "params": model.parameter_count(),
                "train_seconds": round(train_sec, 2),
                "fp32_by_depth": fixed_eval,
                "q4_mixed_T6": q_eval_t6,
                "firstlight_drift": drift,
                "batch1_T6_ms": {"fp32": round(fp_ms, 3), "q4_mixed": round(q_ms, 3)},
            }
    return results


# ---------------------------------------------------------------------------
# Task 2: Non-Solvable S5 Group Word Problem (NC^1-complete, 120 states)
# ---------------------------------------------------------------------------
def build_s5_tables():
    elems = list(permutations(range(5)))
    elem_to_id = {e: i for i, e in enumerate(elems)}
    # 6 generators: identity, 4 adjacent swaps, and 5-cycle
    gens = [
        (0, 1, 2, 3, 4),
        (1, 0, 2, 3, 4),
        (0, 2, 1, 3, 4),
        (0, 1, 3, 2, 4),
        (0, 1, 2, 4, 3),
        (1, 2, 3, 4, 0),
    ]
    # Multiplication table: mult[state_id, gen_id] -> next_state_id
    mult = np.zeros((120, len(gens)), dtype=np.int32)
    for sid, s in enumerate(elems):
        for gid, g in enumerate(gens):
            nxt = tuple(s[g[k]] for k in range(5))
            mult[sid, gid] = elem_to_id[nxt]
    return mult


def sample_s5_batch(rng: np.random.Generator, mult: np.ndarray, batch_size: int, seq_len: int):
    tokens = rng.integers(0, mult.shape[1], size=(batch_size, seq_len), dtype=np.int32)
    states = np.zeros(batch_size, dtype=np.int32)
    for t in range(seq_len):
        states = mult[states, tokens[:, t]]
    return tokens, states


def eval_s5(model: MorphV2, mult: np.ndarray, lengths: tuple[int, ...], n_loops: int, n_examples: int = 384, seed: int = 701) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for L in lengths:
        toks, labels = sample_s5_batch(rng, mult, n_examples, L)
        logits, _ = model(mx.array(toks), n_loops=n_loops, return_all_exits=False)
        preds = np.asarray(mx.argmax(logits, axis=-1))
        out[str(L)] = round(float(np.mean(preds == labels)) * 100.0, 2)
    return out


def run_s5_experiment(steps: int = 1200, batch_size: int = 64, seed: int = 42) -> dict:
    mult = build_s5_tables()
    id_lens = (16, 24, 32)
    ood_lens = (48, 64)
    results = {"num_states": 120, "train_lengths": list(id_lens), "ood_lengths": list(ood_lens)}

    for arm in ("flat_t1", "looped_mixed_k"):
        mx.random.seed(seed)
        rng = np.random.default_rng(seed)
        cfg = MorphV2Config(
            vocab_size=6,
            d_model=128,
            d_ff=256,
            n_heads=2,
            n_kv_heads=2,
            n_prelude=1,
            n_core=2,
            n_coda=1,
            max_loops=6 if arm == "looped_mixed_k" else 1,
            mean_loops=3.5 if arm == "looped_mixed_k" else 1.0,
            all_nope=False,
            tie_loop_norms=True,
            use_message_gate=(arm == "looped_mixed_k"),
            use_v0_residual=True,
            use_situ_glu=True,
            gate_rank=16,
            z_loss_weight=1e-4,
            num_classes=120,
        )
        model = MorphV2(cfg)
        mx.eval(model.parameters())
        opt = HybridNorMuonAdamW(muon_lr=0.015, adam_lr=3e-3, wd_prelude_coda=0.05, wd_core=0.02, grad_clip=1.0)
        ema = WeightEMA(model, decay=0.995)

        def loss_fn(m, toks, labels, n_loops):
            return fixed_prior_multi_step_loss(m, toks, labels, n_loops=n_loops, prefix=0, alpha_depth=0.6, k_bwd=4)

        vg = nn.value_and_grad(model, loss_fn)
        t0 = time.perf_counter()
        for step in range(steps):
            L = int(rng.choice(id_lens))
            toks, labels = sample_s5_batch(rng, mult, batch_size, L)
            n_loops = sample_mixed_k(rng, max_train_loops=6, tail_max=6) if arm == "looped_mixed_k" else 1
            loss, grads = vg(model, mx.array(toks), mx.array(labels), n_loops)
            opt.update(model, grads, lr_mult=wsd_lr_mult(step, steps, warmup_frac=0.08, cooldown_frac=0.20))
            ema.update(model)
            mx.eval(loss, model.parameters(), opt.state, ema.shadow)
            if (step + 1) % 300 == 0 or step == 0:
                print(f"  [S5 {arm}] step {step+1:4d}/{steps} | L={L:2d} T={n_loops} | loss={float(loss.item()):.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

        train_sec = time.perf_counter() - t0
        ema.apply_to(model)
        mx.eval(model.parameters())

        if arm == "flat_t1":
            results["flat_t1"] = {
                "params": model.parameter_count(),
                "train_seconds": round(train_sec, 2),
                "id_acc": eval_s5(model, mult, id_lens, n_loops=1),
                "ood_acc": eval_s5(model, mult, ood_lens, n_loops=1),
            }
        else:
            q_mixed = clone_and_quantize_mixed_4bit(model, naive_all_4bit=False)
            results["looped_mixed_k"] = {
                "params": model.parameter_count(),
                "train_seconds": round(train_sec, 2),
                "id_by_depth": {f"T={k}": eval_s5(model, mult, id_lens, n_loops=k) for k in (1, 2, 4, 6)},
                "ood_by_depth": {f"T={k}": eval_s5(model, mult, ood_lens, n_loops=k) for k in (4, 6, 8)},
                "q4_mixed_id_T6": eval_s5(q_mixed, mult, id_lens, n_loops=6),
                "q4_mixed_ood_T6": eval_s5(q_mixed, mult, ood_lens, n_loops=6),
            }
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default=str(ROOT / "morph_v2" / "results_e5_specialist.json"))
    args = ap.parse_args()

    print("=== E5.1: 4x4 Sudoku Constraint Satisfaction (Board-Disjoint Test) ===", flush=True)
    sudoku_res = run_sudoku_experiment(steps=args.steps, batch_size=args.batch, seed=args.seed)
    print("=== E5.2: Non-Solvable S5 Group Word Problem (120 States, NC^1-Complete) ===", flush=True)
    s5_res = run_s5_experiment(steps=args.steps, batch_size=args.batch, seed=args.seed)

    out = {"experiment": "E5_Hard_Algorithmic_Specialists", "sudoku_4x4": sudoku_res, "s5_group_120": s5_res}
    out_path = Path(args.out)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
