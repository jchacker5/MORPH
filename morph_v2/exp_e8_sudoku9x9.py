"""MORPH v2 Experiment E8: Real 9x9 Sudoku (81 Cells, 6.67e21 Board Space) in 4-Bit MLX.

Scales MORPH v2 + TRM Iterative Answer Feedback to REAL 9x9 Sudoku (3x3 boxes, digits 1..9):
- Decomposed 2D structural embeddings: row_emb[r] + col_emb[c] + box_emb[b]
- Middle-Cycle Sandwich (1 + 2xT + 1, d=256, d_ff=512, GQA 4Q/2KV, ~2.4M params)
- TRM iterative soft-belief feedback (y_t -> core_{t+1}) + Inkling FP32 MessageGate + ResFormer V0
- Compares Iso-Param Flat (T=1) vs MORPH v2 TRM-Loop (T=1..12) AND Self-Verifying Adaptive Halting
  in both FP32 and 4-Bit Mixed-Precision MLX on unseen 9x9 Sudoku puzzles!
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
# Fast 9x9 Sudoku Generator (Symmetry-Permuted Base + Random Valid Masking)
# ---------------------------------------------------------------------------
PEERS_9: list[tuple[int, ...]] = []
for _pos in range(81):
    _r, _c = divmod(_pos, 9)
    _br, _bc = (_r // 3) * 3, (_c // 3) * 3
    _p = set()
    for _i in range(9):
        _p.add(_r * 9 + _i)
        _p.add(_i * 9 + _c)
    for _dr in range(3):
        for _dc in range(3):
            _p.add((_br + _dr) * 9 + (_bc + _dc))
    _p.discard(_pos)
    PEERS_9.append(tuple(sorted(_p)))

BASE_9X9 = np.array(
    [
        [(3 * (r % 3) + r // 3 + c) % 9 + 1 for c in range(9)]
        for r in range(9)
    ],
    dtype=np.int32,
)


def random_solved_9x9(rng: np.random.Generator) -> np.ndarray:
    """Fast uniform-like random valid 9x9 board via band/stack/row/col/digit/transpose group ops."""
    g = BASE_9X9.copy()
    # Permute digits 1..9
    digits = rng.permutation(9) + 1
    g = digits[g - 1]
    # Permute bands and rows within bands
    row_order = []
    for b in rng.permutation(3):
        row_order.extend((3 * b + rng.permutation(3)).tolist())
    g = g[row_order, :]
    # Permute stacks and cols within stacks
    col_order = []
    for s in rng.permutation(3):
        col_order.extend((3 * s + rng.permutation(3)).tolist())
    g = g[:, col_order]
    if rng.random() < 0.5:
        g = g.T
    return g.reshape(81).astype(np.int32)


def solve_logic_uniquely_9x9(puz: list[int]) -> bool:
    """Fast constraint-propagation + MRV uniqueness check (limit=2)."""
    grid = puz.copy()

    def backtrack(limit: int) -> int:
        best_pos = -1
        best_cands = None
        for pos in range(81):
            if grid[pos] != 0:
                continue
            used = 0
            for peer in PEERS_9[pos]:
                v = grid[peer]
                if v:
                    used |= 1 << v
            cands = [v for v in range(1, 10) if not (used & (1 << v))]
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
            total += backtrack(limit - total)
            grid[best_pos] = 0
            if total >= limit:
                return total
        return total

    return backtrack(2) == 1


def make_unique_9x9_dataset(rng: np.random.Generator, count: int, min_blanks: int = 36, max_blanks: int = 46):
    """Generate uniquely solvable 9x9 Sudoku puzzles (35-45 givens, multi-step propagation)."""
    puzs = np.empty((count, 81), dtype=np.int32)
    sols = np.empty((count, 81), dtype=np.int32)
    for i in range(count):
        sol = random_solved_9x9(rng)
        puz = sol.tolist()
        target = int(rng.integers(min_blanks, max_blanks + 1))
        order = rng.permutation(81).tolist()
        blanks = 0
        for pos in order:
            if blanks >= target:
                break
            saved = puz[pos]
            puz[pos] = 0
            # Fast check: check naked single first for speed, else exact MRV uniqueness
            used = {puz[peer] for peer in PEERS_9[pos] if puz[peer] != 0}
            if len(used) == 8 or solve_logic_uniquely_9x9(puz):
                blanks += 1
            else:
                puz[pos] = saved
        puzs[i] = puz
        sols[i] = sol
    return puzs, sols


def is_valid_9x9(board: np.ndarray) -> bool:
    g = board.reshape(9, 9)
    target = {1, 2, 3, 4, 5, 6, 7, 8, 9}
    for i in range(9):
        if set(g[i].tolist()) != target or set(g[:, i].tolist()) != target:
            return False
    for br in (0, 3, 6):
        for bc in (0, 3, 6):
            if set(g[br : br + 3, bc : bc + 3].ravel().tolist()) != target:
                return False
    return True


ROW_IDS_9 = mx.array([i // 9 for i in range(81)], dtype=mx.int32)
COL_IDS_9 = mx.array([i % 9 for i in range(81)], dtype=mx.int32)
BOX_IDS_9 = mx.array([((i // 9) // 3) * 3 + ((i % 9) // 3) for i in range(81)], dtype=mx.int32)


class TRMSudoku9x9(MorphV2):
    """Bidirectional MorphV2 + Decomposed Row/Col/Box Embeddings + TRM Iterative Answer Feedback."""

    def __init__(self, cfg: MorphV2Config):
        super().__init__(cfg)
        self.row_emb = nn.Embedding(9, cfg.d_model)
        self.col_emb = nn.Embedding(9, cfg.d_model)
        self.box_emb = nn.Embedding(9, cfg.d_model)
        self.ans_feedback = nn.Linear(cfg.vocab_size, cfg.d_model, bias=False)
        self.ans_feedback.weight = mx.zeros_like(self.ans_feedback.weight)

    def forward_prelude(self, tokens: mx.array):
        pos = (self.row_emb(ROW_IDS_9) + self.col_emb(COL_IDS_9) + self.box_emb(BOX_IDS_9))[None, :, :]
        h = self.embed_norm(self.embed_tokens(tokens) * (self.cfg.d_model ** 0.5) + pos)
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

    def infer_self_verifying(self, puz_np: np.ndarray, max_loops: int = 12):
        """Self-verifying adaptive depth: halt each puzzle the instant its board satisfies all 9x9 constraints!"""
        N = len(puz_np)
        tokens = mx.array(puz_np)
        e, v0 = self.forward_prelude(tokens)
        h = e
        summaries = [e]
        prev_probs = None
        active = np.arange(N)
        final_filled = np.zeros_like(puz_np)
        depths = np.full(N, max_loops, dtype=np.int32)

        for step in range(1, max_loops + 1):
            if prev_probs is not None:
                h = h + self.ans_feedback(prev_probs.astype(h.dtype))
            h, summaries = self.forward_core_step(h, e, v0, summaries, step_idx=step - 1)
            logits = self._decode_coda(h, e, v0)
            prev_probs = mx.softmax(logits, axis=-1)
            preds = np.asarray(mx.argmax(logits, axis=-1))
            cur_puz = puz_np[active]
            filled = np.where(cur_puz > 0, cur_puz, preds)
            if step == max_loops:
                halt = np.ones(len(active), dtype=bool)
            else:
                halt = np.asarray([is_valid_9x9(b) for b in filled], dtype=bool)
            if halt.any():
                final_filled[active[halt]] = filled[halt]
                depths[active[halt]] = step
            if halt.all():
                break
            if halt.any():
                keep = mx.array(np.flatnonzero(~halt).astype(np.int32))
                h = h[keep]
                e = e[keep]
                if v0 is not None:
                    v0 = v0[keep]
                summaries = [s[keep] for s in summaries]
                prev_probs = prev_probs[keep]
                active = active[~halt]
        return final_filled, depths


def eval_9x9(model: TRMSudoku9x9, puz: np.ndarray, sol: np.ndarray, n_loops: int, batch_size: int = 64) -> dict:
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
        "valid_sudoku_acc": round(float(np.mean([is_valid_9x9(b) for b in filled])) * 100.0, 2),
    }


def eval_9x9_self_verifying(model: TRMSudoku9x9, puz: np.ndarray, sol: np.ndarray, max_loops: int = 12, batch_size: int = 64) -> dict:
    filled_all, depths_all = [], []
    for i in range(0, len(puz), batch_size):
        f, d = model.infer_self_verifying(puz[i : i + batch_size], max_loops=max_loops)
        filled_all.append(f)
        depths_all.append(d)
    filled = np.concatenate(filled_all, axis=0)
    depths = np.concatenate(depths_all, axis=0)
    blank_mask = puz == 0
    return {
        "blank_cell_acc": round(float(np.mean(filled[blank_mask] == sol[blank_mask])) * 100.0, 2),
        "exact_board_acc": round(float(np.mean(np.all(filled == sol, axis=-1))) * 100.0, 2),
        "valid_sudoku_acc": round(float(np.mean([is_valid_9x9(b) for b in filled])) * 100.0, 2),
        "mean_depth": round(float(np.mean(depths)), 3),
        "std_depth": round(float(np.std(depths)), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-pool", type=int, default=8000)
    ap.add_argument("--test-size", type=int, default=256)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default=str(ROOT / "morph_v2" / "results_e8_sudoku9x9.json"))
    args = ap.parse_args()

    t_gen = time.perf_counter()
    train_puz, train_sol = make_unique_9x9_dataset(np.random.default_rng(101), args.train_pool, min_blanks=36, max_blanks=46)
    test_puz, test_sol = make_unique_9x9_dataset(np.random.default_rng(2026), args.test_size, min_blanks=36, max_blanks=46)
    mean_blanks = float(np.mean(test_puz == 0) * 81.0)
    print(f"[E8 9x9 Sudoku] generated train={args.train_pool} test={args.test_size} mean_blanks={mean_blanks:.2f}/81 in {time.perf_counter()-t_gen:.1f}s", flush=True)

    results = {"experiment": "E8_Real_9x9_Sudoku_TRM", "train_pool": args.train_pool, "test_size": args.test_size, "mean_blanks": round(mean_blanks, 2)}

    for arm in ("flat_t1", "trm_looped"):
        mx.random.seed(args.seed)
        rng = np.random.default_rng(args.seed)
        cfg = MorphV2Config(
            vocab_size=10,  # 0=blank, 1..9=digits
            d_model=256,
            d_ff=512,
            n_heads=4,
            n_kv_heads=2,
            n_prelude=1,
            n_core=2,
            n_coda=1,
            max_loops=8 if arm == "trm_looped" else 1,
            mean_loops=4.5 if arm == "trm_looped" else 1.0,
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
        model = TRMSudoku9x9(cfg)
        mx.eval(model.parameters())
        params = model.parameter_count()
        print(f"[E8 {arm}] params={params:,} steps={args.steps} B={args.batch}", flush=True)

        opt = HybridNorMuonAdamW(muon_lr=0.015, adam_lr=3e-3, wd_prelude_coda=0.05, wd_core=0.02, grad_clip=1.0)
        ema = WeightEMA(model, decay=0.995)

        def loss_fn(m, puz, sol, n_loops):
            return fixed_prior_multi_step_loss(m, puz, sol, n_loops=n_loops, prefix=0, alpha_depth=0.6, k_bwd=4)

        vg = nn.value_and_grad(model, loss_fn)
        t0 = time.perf_counter()
        for step in range(args.steps):
            idx = rng.integers(0, len(train_puz), size=args.batch)
            n_loops = sample_mixed_k(rng, max_train_loops=8, tail_max=8) if arm == "trm_looped" else 1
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
                "eval_T1": eval_9x9(model, test_puz, test_sol, n_loops=1),
            }
        else:
            by_depth = {f"T={k}": eval_9x9(model, test_puz, test_sol, n_loops=k) for k in (1, 2, 4, 6, 8, 12)}
            sv_fp = eval_9x9_self_verifying(model, test_puz, test_sol, max_loops=12)
            q_mixed = clone_and_quantize_mixed_4bit(model, naive_all_4bit=False)
            drift = firstlight_loop_drift(model, q_mixed, mx.array(test_puz[:16]), max_loops=8)
            q_t8 = eval_9x9(q_mixed, test_puz, test_sol, n_loops=8)
            sv_q4 = eval_9x9_self_verifying(q_mixed, test_puz, test_sol, max_loops=12)
            fp_ms = benchmark_batch1_latency(model, mx.array(test_puz[:1]), n_loops=8)
            q_ms = benchmark_batch1_latency(q_mixed, mx.array(test_puz[:1]), n_loops=8)
            results["trm_looped"] = {
                "params": params,
                "train_seconds": round(train_sec, 2),
                "fp32_by_depth": by_depth,
                "fp32_self_verifying_max12": sv_fp,
                "q4_mixed_T8": q_t8,
                "q4_self_verifying_max12": sv_q4,
                "firstlight_drift": drift,
                "batch1_T8_ms": {"fp32": round(fp_ms, 3), "q4_mixed": round(q_ms, 3)},
            }

    Path(args.out).write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
