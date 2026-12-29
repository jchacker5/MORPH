# MORPH v2 — Inkling-Style Looped Transformer (4-Bit MLX + Colab Scale-Up)

MORPH v2 resolves every failure mode identified in the original MORPH v1 report (halting collapse to `T=1` or `T=4`, Boolean `128 → 1024` extrapolation drop to `56.25%`, 30M prototype losing to a smoothed bigram, and 4-bit quantization drift across recurrent passes) and adds a turnkey Google Colab (L4/A100) → 4-bit Apple M4 MLX pipeline.

## Architecture (`morph_v2/arch.py`, `optim.py`, `quant.py`)

- **Middle-Cycle Sandwich (`P – R^T – C`):** Separate Prelude, looped Core (`T ∈ {1..4}`), and Coda with `dim % 128 == 0` alignment for Apple M4 Metal `qmv`/`qmm`.
- **Peri-LN (Ouro-norm):** Pre- and post-sublayer RMSNorm inside every residual branch, with per-loop RMSNorm + zero-GEMM discrete AdaLN/FiLM (or tied-norm mode for unbounded length/depth extrapolation).
- **Inkling 4-Query FP32 `MessageGate`:** Cross-pass residual injection `x' = (1 - f) ⊙ x + g ⊙ m` with asymmetric zero-init (`W_f = W_g = 0`, random `W_d`) kept permanently in FP32/BF16 to eliminate 4-bit Feedback Exposure.
- **Attention & FFN:** Per-head QK-RMSNorm (pre-RoPE), Hybrid `0.75-p-RoPE` (`θ=100k`) / `NoPE + SSMax` (All-NoPE + SSMax on algorithmic extrapolation), ResFormer `V0` value residual, Soft-Capped SwiGLU (`SiTU-GLU`, caps `4.0 / 25.0`), Prelude → Coda skip, and Loop-μP branch scaling `1 / (T_mean · √m_L)`.
- **Optimizer & Halting:** **NorMuon** (5-step Polar Express + Moonlight RMS scaling + Cautious Weight Decay) + **Aux-AdamW** (`bias_correction=True`, fixing MLX's default `False`) + **WSD (`1 - sqrt` cooldown)** + **Weight EMA**. Stage 1 trains with zero learned halt gate (`Mixed-K` depth sampling); Stage 2 uses zero-training Margin / KL / State-Delta halting calibrated post-Q4.
- **Loop-Aware Mixed-Precision 4-Bit MLX:** Custom `morph_v2_quant_predicate` quantizes looped Core/FFN to 4-bit affine (`g=64`), keeps `v_proj/o_proj/embed/lm_head` at 8-bit (`g=64`), and keeps `MessageGate`/norms/scalars/routers in FP32.

## Verified Apple M4 (32 GB, MLX) Results

| Experiment | Metric | MORPH v1 Ref | MORPH v2 FP32 | MORPH v2 4-Bit MLX | Compression / Drift |
|---|---|---:|---:|---:|---|
| **E4: Boolean ID (`32–128`)** | Accuracy | 85.53% adapt / 95.66% rand | **99.83%** (1.09 loops) | **99.83%** (1.09 loops) | `5.10×` · **100.0%** top-1 agree (`T=1..4`) |
| **E4: Boolean OOD (`L=1024`)** | Accuracy | 56.25% adapt / 65.63% fix2 | **99.22%** (`T=2,4,6`) | **99.22%** (`T=4`) | `KL ≤ 1.6e-4` across all 4 loops |
| **E1: Byte-LM (707K, Plays)** | Test BPB | 2.789 (118K, `T=1`) | **2.6090** (`T=4`) / **2.6146** (adapt `2.11`) | **2.6163** (`T=4`) / **2.6208** (adapt `2.03`) | `4.82×` · `1.18×` faster · KL falls `T=1→4` |
| **E2: 30M Revenge (524 KB)** | Test BPB | 3.868 (30.3M, `T=4`) | **2.6764** (`T=2`) / **2.6827** (`T=3`) | **2.6844** (adapt `3.0`) / **2.6976** (`T=4`) | `5.65×` (`114→20.3 MB`) · **`1.86×` faster** |
| **E3: Byte-BPE (`V=1024`, 2.66M)** | UTF-8 BPB | 2.6166 (iso-param flat `T=1`) | **2.5694** (`54.28` PPL, `T=3`/adapt) | **2.5764** (`T=4`) / **2.5799** (adapt `2.00`) | `5.03×` · KL falls `0.031 → 0.021` (`T=1→4`) |
| **E5.1: 4×4 Sudoku (Board-Disjoint)** | Valid Board | 73.63% (iso-param flat `T=1`) | **76.95%** (`T=4`, `+3.32 pp`) | **72.85%** (`90.8%` cell, `2.20 ms`) | `5.05×` · top-1 agree **98.6% → 99.6%** (`T=1→6`) |
| **E5.2: $S_5$ Group (`L=16..32`, 120-way)** | Final-Tok Acc | 0.78% (chance `0.83%`) | 1.04% (barren plateau w/o prefix/curriculum) | 0.78% | Confirms $NC^1$ needs curriculum/prefix supervision |
| **E6.2: Unique 4×4 Sudoku (TRM Loop)** | Exact Board | 87.30% (iso-param flat `T=1`) | **100.00%** (`T=4,6,8`, 512/512 unseen!) | **100.00%** (`T=6`, `534 KB`) | `5.03×` · KL shrinks **55×** (`5e-4 → 9e-6`) |
| **E7: Unseen 6×6 Sudoku (28.2M space)** | Exact Board | 26.17% (iso-param flat `T=1`) | **89.84%** (`T=4`) / **88.48%** (`T=12`, 2× depth!) | **89.84%** (`T=6`, `1.88 MB`, `3.99 ms`) | `5.15×` · **+63.7 pp** vs flat · **99.74%** top-1 agree |
| **E8: Real 9×9 Sudoku (`6.7e21` space)** | Exact Board | 19.53% (iso-param flat `T=1`) | **97.66%** (`T=12` / self-verify `2.77` loops) | **97.66%** (self-verify `2.79` loops, `1.85 MB`) | `5.22×` · **+78.1 pp (5×)** vs flat · **99.9%** top-1 agree |
| **E11: Byte-BPE + Smear + QK1.15 + DWQ** | UTF-8 BPB | 2.5764 (E3 Q4) / 2.5694 (E3 FP32) | **2.5591** (`53.42` PPL, `T=3`) | **2.5623** (post-DWQ, `2.62 ms`) | `5.03×` · **4-bit Q4 beats old FP32** (`-0.0141` Q4 Δ) |
| **E13: LoopMTP + LoopOPD + DeepBias** | UTF-8 BPB | 2.5623 (E11 Q4) / 2.5591 (E11 FP32) | **2.5289** (`50.97` PPL, `T=3`) | **2.5234** (`50.54` PPL, `T=3` post-DWQ) | `5.03×` · **0 extra inf params · `-0.0389` Q4 Δ · `T=1` Q4 (`2.5524`) beats old `T=3`!** |
| **E14: LoopAWQ (`0.42s` PTQ) + DWQ** | Q4 Drift / BPB | `0.02186` KL / `2.5330` BPB (RTN) | `2.5321` (shared master) | **`2.5301`** (`5.03×`) / **`2.5297`** (`5.54×` agg) | **Exact FP32 invariance (`2.3e-5`) · `-10.5%` to `-15.5%` KL drift vs RTN** |

## Reproduce Locally on Apple Silicon (MLX)

From the MORPH repository root:

```sh
# E4: Boolean Reasoning & 64 -> 1024 Length Extrapolation
.venv/bin/python morph_v2/exp_reasoning.py --steps 1200 --batch 64 --seed 42 --out morph_v2/results_e4_reasoning.json

# E1: Tiny Shakespeare + Sonnets Byte-LM (707K)
.venv/bin/python morph_v2/exp_lm.py --steps 1200 --batch 64 --seed 42 --out morph_v2/results_e1_lm.json

# E2: 30M Prototype Revenge (28.6M unique / 76M effective, exact 524,288-byte match)
.venv/bin/python morph_v2/exp_30m_revenge.py --steps 512 --batch 16 --seed 11 --out morph_v2/results_e2_30m.json

# E3: Byte-Level BPE LM (V=1024, UTF-8 BPB invariant comparison)
.venv/bin/python morph_v2/exp_bpe_lm.py --vocab-size 1024 --steps 1000 --batch 32 --seed 42 --out morph_v2/results_e3_bpe.json

# E6: Prefix S5 + Unique-Solution Board-Disjoint 4x4 Sudoku (100% Exact in 4-Bit MLX)
.venv/bin/python morph_v2/exp_e6_nc1_and_trm_sudoku.py --s5-steps 1600 --sudoku-steps 1200 --batch 64 --seed 42 --out morph_v2/results_e6_nc1_trm.json

# E7: Unseen 6x6 Sudoku (28.2M Board Space, +63.7 pp over Flat in 4-Bit MLX)
.venv/bin/python morph_v2/exp_e7_sudoku6x6.py --train-pool 6000 --test-size 512 --steps 2000 --batch 64 --seed 42 --out morph_v2/results_e7_sudoku6x6.json

# E8: Real 9x9 Sudoku (81 cells, 97.66% Exact in 4-Bit MLX @ 2.79 mean loops vs 19.53% Flat)
.venv/bin/python morph_v2/exp_e8_sudoku9x9.py --train-pool 8000 --test-size 256 --steps 2000 --batch 64 --seed 42 --out morph_v2/results_e8_sudoku9x9.json
```

## Google Colab (L4 / A100) Scale-Up → 4-Bit MLX

Open `morph_v2/MORPH_v2_Colab_Training.ipynb` in Google Colab (backed by `morph_v2/colab_train_morph_v2.py`):
- **Track A (`--track scratch`):** From-scratch BPE Inkling-Looper (`small_127m` on L4 / `mid_369m` on A100) with PyTorch NorMuon (Polar Express + CWD), WSD `1-sqrt`, EMA, per-loop `torch.utils.checkpoint`, and 10% WSD QAT-STE 4-bit cooldown.
- **Track B (`--track concertina`):** Fast-SOTA Concertina `N=2` adjacent-layer folding on `Qwen3-1.7B` / `Qwen3-4B` with truncated-SVD per-loop LoRA (`r_attn=64, r_ffn=128`) and chunked top-`k` KL + CE distillation.
- **Convert to 4-Bit MLX on M4:**
  ```sh
  .venv/bin/python morph_v2/convert_to_mlx.py --ckpt-dir ./morph_v2_colab_ckpt --out-dir ./morph_v2_mlx_q4
  ```
