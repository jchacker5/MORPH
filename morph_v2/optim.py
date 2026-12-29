"""NorMuon (5-step Polar Express + Cautious Weight Decay) + Aux-AdamW + WSD + EMA in MLX.

Fixes the hidden MLX trap where mlx.optimizers.AdamW defaults to bias_correction=False,
and implements Moonlight RMS scaling (0.2 * sqrt(max(A, B))) + differential weight decay
(0.10 Prelude/Coda, 0.05 Looped Core, 0.0 Embeddings/Norms/Gates/Scalars).
"""
from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map, tree_unflatten

# Polar Express 5-step Remez minimax coefficients (Amsel et al. / modded-nanogpt 2025-2026)
POLAR_EXPRESS_COEFFS = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)


def polar_express_orthogonalize(G: mx.array, eps: float = 1e-7) -> mx.array:
    """5-step Polar Express orthogonalization for a 2D matrix."""
    transposed = G.shape[0] > G.shape[1]
    X = G.T if transposed else G
    X = X.astype(mx.float32)
    norm = mx.linalg.norm(X) + eps
    X = X / norm
    for a, b, c in POLAR_EXPRESS_COEFFS:
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.T if transposed else X


def is_muon_param(path: str, arr: mx.array) -> bool:
    if arr.ndim != 2:
        return False
    exclude = (
        "embed_tokens",
        "lm_head",
        "readout",
        "message_gate",
        "adaln",
        "router",
    )
    if any(k in path for k in exclude):
        return False
    return True


def is_no_wd_param(path: str, arr: mx.array) -> bool:
    if arr.ndim < 2:
        return True
    no_wd = (
        "embed_tokens",
        "lm_head",
        "readout",
        "message_gate",
        "adaln",
        "norm",
        "ssmax",
        "v0_",
        "skip_scale",
        "smear_gate",
        "router",
    )
    return any(k in path for k in no_wd)


def wsd_lr_mult(step: int, total_steps: int, warmup_frac: float = 0.05, cooldown_frac: float = 0.15, min_ratio: float = 0.05) -> float:
    """Warmup - Stable - (1 - sqrt(progress)) Cooldown schedule."""
    warmup_steps = max(1, int(total_steps * warmup_frac))
    cooldown_steps = max(1, int(total_steps * cooldown_frac))
    stable_end = total_steps - cooldown_steps
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if step < stable_end:
        return 1.0
    progress = min(1.0, float(step - stable_end) / float(cooldown_steps))
    decay = 1.0 - math.sqrt(progress)
    return min_ratio + (1.0 - min_ratio) * decay


class HybridNorMuonAdamW:
    """NorMuon (Polar Express + Cautious WD) for 2D hidden weights + Aux-AdamW (bias_correction=True)."""

    def __init__(
        self,
        muon_lr: float = 0.015,
        adam_lr: float = 3e-3,
        muon_momentum: float = 0.95,
        adam_betas: tuple[float, float] = (0.9, 0.95),
        wd_prelude_coda: float = 0.10,
        wd_core: float = 0.05,
        eps: float = 1e-8,
        grad_clip: float = 1.0,
    ):
        self.muon_lr = muon_lr
        self.adam_lr = adam_lr
        self.muon_momentum = muon_momentum
        self.beta1, self.beta2 = adam_betas
        self.wd_prelude_coda = wd_prelude_coda
        self.wd_core = wd_core
        self.eps = eps
        self.grad_clip = grad_clip
        self.step_count = 0
        self.state: dict[str, dict[str, mx.array]] = {}

    def _clip_grads(self, flat_grads: list[tuple[str, mx.array]]) -> list[tuple[str, mx.array]]:
        if self.grad_clip <= 0:
            return flat_grads
        sq = mx.array(0.0, dtype=mx.float32)
        for _, g in flat_grads:
            sq = sq + mx.sum(g.astype(mx.float32) ** 2)
        total_norm = mx.sqrt(sq)
        scale = mx.minimum(mx.array(1.0, dtype=mx.float32), self.grad_clip / (total_norm + 1e-6))
        return [(k, (g.astype(mx.float32) * scale).astype(g.dtype)) for k, g in flat_grads]

    def update(self, model: Any, grads: Any, lr_mult: float = 1.0) -> None:
        self.step_count += 1
        t = self.step_count
        flat_params = dict(tree_flatten(model.trainable_parameters()))
        flat_grads = self._clip_grads(tree_flatten(grads))

        updated_flat = []
        bc1 = 1.0 - self.beta1 ** t
        bc2 = 1.0 - self.beta2 ** t

        for path, g in flat_grads:
            p = flat_params[path]
            pf = p.astype(mx.float32)
            gf = g.astype(mx.float32)

            if is_muon_param(path, p):
                st = self.state.setdefault(
                    path,
                    {
                        "buf": mx.zeros_like(pf),
                        "v_row": mx.zeros((pf.shape[0], 1), dtype=mx.float32),
                    },
                )
                buf = self.muon_momentum * st["buf"] + gf
                st["buf"] = buf
                # Nesterov momentum
                g_nesterov = gf + self.muon_momentum * buf
                O = polar_express_orthogonalize(g_nesterov)

                # NorMuon: neuron-wise (row-wise) RMS second-moment normalization
                row_ms = mx.mean(O * O, axis=-1, keepdims=True)
                v_row = self.beta2 * st["v_row"] + (1.0 - self.beta2) * row_ms
                st["v_row"] = v_row
                v_row_hat = v_row / bc2
                O_norm = O / (mx.sqrt(v_row_hat) + 1e-6)
                # Preserve Moonlight RMS norm
                moonlight = 0.2 * math.sqrt(max(pf.shape[0], pf.shape[1]))
                cur_rms = mx.sqrt(mx.mean(O_norm * O_norm) + 1e-8)
                upd = O_norm * (moonlight / cur_rms)

                lr = self.muon_lr * lr_mult
                wd = self.wd_core if path.startswith("core.") else self.wd_prelude_coda
                # Cautious Weight Decay: decay only where sign(upd) == sign(pf)
                if wd > 0.0:
                    mask = (upd * pf >= 0).astype(mx.float32)
                    pf = pf - lr * wd * mask * pf
                pf = pf - lr * upd
            else:
                st = self.state.setdefault(
                    path,
                    {"m": mx.zeros_like(pf), "v": mx.zeros_like(pf)},
                )
                m = self.beta1 * st["m"] + (1.0 - self.beta1) * gf
                v = self.beta2 * st["v"] + (1.0 - self.beta2) * (gf * gf)
                st["m"] = m
                st["v"] = v
                m_hat = m / bc1
                v_hat = v / bc2

                # 5x LR boost for scalar residual gates (V0, skip_scale)
                is_scalar_gate = ("v0_" in path) or ("skip_scale" in path)
                lr = self.adam_lr * (5.0 if is_scalar_gate else 1.0) * lr_mult
                wd = 0.0 if is_no_wd_param(path, p) else (self.wd_core if path.startswith("core.") else self.wd_prelude_coda)
                if wd > 0.0:
                    pf = pf * (1.0 - lr * wd)
                pf = pf - lr * m_hat / (mx.sqrt(v_hat) + self.eps)

            updated_flat.append((path, pf.astype(p.dtype)))

        model.update(tree_unflatten(updated_flat))


class WeightEMA:
    """FP32 Weight EMA (TRM +7.5 pp, Huginn +5.15 GSM8K, smooths weight tails for 4-bit)."""

    def __init__(self, model: Any, decay: float = 0.995):
        self.decay = decay
        self.shadow = {k: v.astype(mx.float32) for k, v in tree_flatten(model.trainable_parameters())}

    def update(self, model: Any) -> None:
        d = self.decay
        for k, v in tree_flatten(model.trainable_parameters()):
            self.shadow[k] = d * self.shadow[k] + (1.0 - d) * v.astype(mx.float32)

    def apply_to(self, model: Any) -> dict[str, mx.array]:
        backup = {k: v for k, v in tree_flatten(model.trainable_parameters())}
        model.update(tree_unflatten([(k, self.shadow[k].astype(backup[k].dtype)) for k in backup]))
        return backup

    def restore(self, model: Any, backup: dict[str, mx.array]) -> None:
        model.update(tree_unflatten(list(backup.items())))
