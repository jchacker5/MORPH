"""MORPH v2 ('Inkling-Nano') MLX Architecture.

Synthesized from 50 deep literature scouts + Gemini Neon xhigh & Carbon blueprints:
- Middle-Cycle Sandwich (Prelude - Core^T - Coda), all dims aligned to 128 for M4 Metal qmv/qmm
- Peri-LN (Ouro-norm: pre- AND post-sublayer RMSNorm inside residual branch)
- Per-loop unshared RMSNorm + zero-GEMM Discrete AdaLN/FiLM (optional tied-norm extrapolation mode)
- Inkling 4-query rank-r FP32 MessageGate: x' = (1 - f) * x + g * m (zero-init W_f, W_g)
- Per-head QK-RMSNorm (pre-RoPE) + Hybrid 0.75-p-RoPE (theta=100k) / NoPE + SSMax
- ResFormer V0 value residual (untied per-visit FP32 scalars)
- Soft-Capped SwiGLU (SiTU-GLU: gate_cap=4.0, up_cap=25.0)
- Cross-stage Prelude -> Coda residual skip
- Loop-muP branch scaling: eps_core = 1 / (T_mean * sqrt(m_L))
- Decoupled Stage-2 Zero-Training Adaptive Halting (State Delta + Cosine OR Logit Margin / KL)
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np


@dataclass
class MorphV2Config:
    vocab_size: int = 256
    d_model: int = 128
    d_ff: int = 256
    n_heads: int = 2
    n_kv_heads: int = 2
    n_prelude: int = 1
    n_core: int = 2
    n_coda: int = 1
    max_loops: int = 4
    mean_loops: float = 2.5
    rope_theta: float = 100_000.0
    rope_fraction: float = 0.75
    all_nope: bool = False  # True for algorithmic length extrapolation (64 -> 1024+)
    tie_loop_norms: bool = False  # True for unbounded depth/length extrapolation
    use_message_gate: bool = True
    use_v0_residual: bool = True
    use_situ_glu: bool = True
    gate_rank: int = 16
    logit_softcap: float = 0.0  # 0.0 disables; 30.0 optional
    z_loss_weight: float = 1e-4
    tie_embeddings: bool = True
    causal: bool = True
    use_causal_smear: bool = True
    qk_sharpness: float = 1.15
    num_classes: Optional[int] = None  # None = LM head; int = classification readout
    norm_reg_weight: float = 0.0

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def eff_depth(self) -> float:
        return self.n_prelude + self.mean_loops * self.n_core + self.n_coda


def rms_norm_no_gain(x: mx.array, eps: float = 1e-6) -> mx.array:
    xf = x.astype(mx.float32)
    inv = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (xf * inv).astype(x.dtype)


class SoftCappedSwiGLU(nn.Module):
    """Inkling 2 Mini / Kimi K3 SiTU-GLU strictly bounded in [-100, +100]."""

    def __init__(self, d_model: int, d_ff: int, use_situ: bool = True):
        super().__init__()
        self.use_situ = use_situ
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        g = self.gate_proj(x)
        u = self.up_proj(x)
        if self.use_situ:
            g_act = (4.0 * mx.tanh(g * 0.25)) * mx.sigmoid(g)
            u_act = 25.0 * mx.tanh(u * 0.04)
            return self.down_proj(g_act * u_act)
        return self.down_proj(nn.silu(g) * u)


class Attention(nn.Module):
    """Per-head QK-RMSNorm + Hybrid 0.75-p-RoPE / NoPE+SSMax + ResFormer V0."""

    def __init__(
        self,
        cfg: MorphV2Config,
        is_global_nope: bool,
        max_visits: int = 1,
    ):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.is_global_nope = is_global_nope or cfg.all_nope
        self.use_v0 = cfg.use_v0_residual
        self.causal = cfg.causal
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)

        # Per-head QK-RMSNorm (pre-RoPE, FP32-safe; nanochat qk_sharpness boost)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.q_norm.weight = mx.full((self.head_dim,), cfg.qk_sharpness, dtype=mx.float32)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)

        if self.is_global_nope:
            # Scalable-Softmax (SSMax): acts from token 1
            self.ssmax_s = mx.full((1, cfg.n_heads, 1, 1), 0.43, dtype=mx.float32)
            self.ssmax_b = mx.zeros((1, cfg.n_heads, 1, 1), dtype=mx.float32)
            self.rope = None
        else:
            rot_dims = max(8, int(round(self.head_dim * cfg.rope_fraction)) // 2 * 2)
            self.rope = nn.RoPE(rot_dims, traditional=False, base=cfg.rope_theta)
            self.ssmax_s = None
            self.ssmax_b = None

        # Untied per-visit ResFormer V0 scalars (FP32)
        if self.use_v0:
            self.v0_curr = mx.full((max_visits,), 0.5, dtype=mx.float32)
            self.v0_skip = mx.full((max_visits,), 0.5, dtype=mx.float32)

    def __call__(
        self,
        x: mx.array,
        v0: Optional[mx.array] = None,
        visit_idx: int = 0,
        return_v: bool = False,
    ):
        B, S, _ = x.shape
        q = self.q_proj(x).reshape(B, S, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, S, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v_raw = self.v_proj(x).reshape(B, S, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        if self.use_v0 and v0 is not None:
            idx = min(visit_idx, self.v0_curr.shape[0] - 1)
            v = self.v0_curr[idx].astype(v_raw.dtype) * v_raw + self.v0_skip[idx].astype(v_raw.dtype) * v0
        else:
            v = v_raw

        # Per-head QK-RMSNorm before RoPE/SSMax
        q = self.q_norm(q)
        k = self.k_norm(k)

        if self.is_global_nope:
            pos = mx.arange(1, S + 1, dtype=mx.float32)
            log_pos = mx.log(mx.maximum(pos, 2.0)).reshape(1, 1, S, 1)
            ss_scale = (self.ssmax_s * log_pos + self.ssmax_b).astype(q.dtype)
            q = q * ss_scale
        else:
            q = self.rope(q)
            k = self.rope(k)

        attn = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.scale, mask="causal" if self.causal else None
        )
        out = self.o_proj(attn.transpose(0, 2, 1, 3).reshape(B, S, -1))
        if return_v:
            return out, v_raw
        return out


class PeriLNBlock(nn.Module):
    """Ouro-norm / Peri-LN block with optional per-loop RMSNorm + discrete AdaLN/FiLM."""

    def __init__(
        self,
        cfg: MorphV2Config,
        is_global_nope: bool,
        is_core: bool = False,
    ):
        super().__init__()
        self.is_core = is_core
        self.tie_loop_norms = cfg.tie_loop_norms
        n_visits = 1 if (not is_core or cfg.tie_loop_norms) else cfg.max_loops
        self.n_visits = n_visits

        self.in_att_norms = [nn.RMSNorm(cfg.d_model, eps=1e-6) for _ in range(n_visits)]
        self.out_att_norms = [nn.RMSNorm(cfg.d_model, eps=1e-6) for _ in range(n_visits)]
        self.in_ffn_norms = [nn.RMSNorm(cfg.d_model, eps=1e-6) for _ in range(n_visits)]
        self.out_ffn_norms = [nn.RMSNorm(cfg.d_model, eps=1e-6) for _ in range(n_visits)]

        self.attn = Attention(cfg, is_global_nope=is_global_nope, max_visits=n_visits)
        self.ffn = SoftCappedSwiGLU(cfg.d_model, cfg.d_ff, use_situ=cfg.use_situ_glu)

        # Loop-muP branch scaling: 1 / (T_mean * sqrt(m_L)) for core, 1.0 for prelude/coda
        m_L = max(1.0, cfg.eff_depth / 8.0)
        self.eps_scale = (1.0 / (cfg.mean_loops * math.sqrt(m_L))) if is_core else 1.0

        # Zero-GEMM discrete AdaLN/FiLM conditioning for looped core
        if is_core and not cfg.tie_loop_norms:
            # shape: (n_visits, 4, d_model): delta_att, alpha_att, delta_ffn, alpha_ffn
            self.adaln_table = mx.zeros((n_visits, 4, cfg.d_model), dtype=mx.float32)
        else:
            self.adaln_table = None

    def __call__(
        self,
        h: mx.array,
        v0: Optional[mx.array] = None,
        visit_idx: int = 0,
        return_v: bool = False,
    ):
        v_i = 0 if self.n_visits == 1 else min(visit_idx, self.n_visits - 1)
        u = self.in_att_norms[v_i](h)
        if self.adaln_table is not None:
            d_att = self.adaln_table[v_i, 0].astype(u.dtype)
            a_att = self.adaln_table[v_i, 1].astype(u.dtype)
            d_ffn = self.adaln_table[v_i, 2].astype(u.dtype)
            a_ffn = self.adaln_table[v_i, 3].astype(u.dtype)
            u = u * (1.0 + d_att)
        else:
            a_att = 0.0
            d_ffn = 0.0
            a_ffn = 0.0

        if return_v:
            att_out, v_raw = self.attn(u, v0=v0, visit_idx=v_i, return_v=True)
        else:
            att_out = self.attn(u, v0=v0, visit_idx=v_i, return_v=False)
            v_raw = None

        att_branch = self.out_att_norms[v_i](att_out)
        if self.adaln_table is not None:
            att_branch = att_branch * (1.0 + a_att)
        h = h + self.eps_scale * att_branch

        w = self.in_ffn_norms[v_i](h)
        if self.adaln_table is not None:
            w = w * (1.0 + d_ffn)
        ffn_branch = self.out_ffn_norms[v_i](self.ffn(w))
        if self.adaln_table is not None:
            ffn_branch = ffn_branch * (1.0 + a_ffn)
        h = h + self.eps_scale * ffn_branch

        if return_v:
            return h, v_raw
        return h


class MessageGate(nn.Module):
    """Inkling 2 Mini cross-pass message passing + rank-r FP32 additive gate.

    x' = (1 - f) * x + g * m, with W_f = W_g = 0 at init -> exact identity, nonzero grad.
    NEVER quantized to 4-bit (eliminates Feedback Exposure).
    """

    def __init__(self, d_model: int, rank: int = 16, n_queries: int = 4):
        super().__init__()
        self.d_model = d_model
        self.n_queries = n_queries
        self.queries = mx.zeros((n_queries, d_model), dtype=mx.float32)
        self.w_d = nn.Linear(2 * d_model, rank, bias=False)
        self.w_f = nn.Linear(rank, d_model, bias=False)
        self.w_g = nn.Linear(rank, d_model, bias=False)
        # Asymmetric zero-init: random w_d, exact zero w_f and w_g
        self.w_f.weight = mx.zeros_like(self.w_f.weight)
        self.w_g.weight = mx.zeros_like(self.w_g.weight)

    def __call__(self, x: mx.array, summaries: list[mx.array]) -> mx.array:
        # summaries: list of M tensors (B, S, D)
        normed = [rms_norm_no_gain(s).astype(mx.float32) for s in summaries]
        U = mx.stack(normed, axis=-2)  # (B, S, M, D)
        # 4 learned queries attend over M summaries and average into cross-pass message
        # scores: (B, S, Q, M)
        scores = mx.einsum("qd,bsmd->bsqm", self.queries, U) * (self.d_model ** -0.5)
        weights = mx.softmax(scores, axis=-1)
        m = mx.einsum("bsqm,bsmd->bsqd", weights, U).mean(axis=-2)  # (B, S, D) in FP32

        x_bar = rms_norm_no_gain(x).astype(mx.float32)
        m_bar = rms_norm_no_gain(m).astype(mx.float32)
        z = self.w_d(mx.concatenate([x_bar, m_bar], axis=-1))
        f = mx.tanh(self.w_f(z))
        g = mx.tanh(self.w_g(z))
        out = (1.0 - f) * x.astype(mx.float32) + g * m
        return out.astype(x.dtype)


class MorphV2(nn.Module):
    """Complete MORPH v2 Inkling-Nano Looped Transformer."""

    def __init__(self, cfg: MorphV2Config):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.embed_norm = nn.RMSNorm(cfg.d_model, eps=1e-6)
        # modded-nanogpt causal 1-token Smear gate (E11 KEEP: +256 FP32 params, zero-init)
        self.smear_gate = (
            mx.zeros((cfg.d_model,), dtype=mx.float32) if (cfg.causal and cfg.use_causal_smear) else None
        )

        # Prelude blocks (first layer is RoPE unless all_nope)
        self.prelude = [
            PeriLNBlock(cfg, is_global_nope=False, is_core=False)
            for _ in range(cfg.n_prelude)
        ]

        # Looped Core blocks: hybrid 3:1 RoPE:NoPE+SSMax (always includes last core block)
        self.core = [
            PeriLNBlock(
                cfg,
                is_global_nope=((i + 1) % 4 == 0) or (i == cfg.n_core - 1) or cfg.all_nope,
                is_core=True,
            )
            for i in range(cfg.n_core)
        ]

        # Cross-pass Inkling MessageGate
        self.message_gate = (
            MessageGate(cfg.d_model, rank=cfg.gate_rank) if cfg.use_message_gate else None
        )

        # Coda blocks
        self.coda = [
            PeriLNBlock(cfg, is_global_nope=False, is_core=False)
            for _ in range(cfg.n_coda)
        ]

        # Cross-stage Prelude -> Coda residual skip (FP32 scalar, init 0.1)
        self.skip_scale = mx.array(0.1, dtype=mx.float32)
        self.final_norm = nn.RMSNorm(cfg.d_model, eps=1e-6)

        if cfg.num_classes is not None:
            self.readout = nn.Linear(cfg.d_model, cfg.num_classes)
            self.lm_head = None
        elif not cfg.tie_embeddings:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            self.readout = None
        else:
            self.lm_head = None
            self.readout = None

        self._apply_mup_init()

    def _apply_mup_init(self):
        cfg = self.cfg
        m_N = max(1.0, cfg.d_model / 256.0)
        sigma_in = 0.02 / math.sqrt(m_N)
        sigma_out = 0.02 / math.sqrt(2.0 * cfg.eff_depth * m_N)
        # Re-init embedding with sqrt(2/(5d))
        emb_std = math.sqrt(2.0 / (5.0 * cfg.d_model))
        self.embed_tokens.weight = mx.random.normal(
            self.embed_tokens.weight.shape, scale=emb_std
        )
        for blk_list in (self.prelude, self.core, self.coda):
            for blk in blk_list:
                for lin in (blk.attn.q_proj, blk.attn.k_proj, blk.attn.v_proj, blk.ffn.gate_proj, blk.ffn.up_proj):
                    lin.weight = mx.random.normal(lin.weight.shape, scale=sigma_in)
                for lin in (blk.attn.o_proj, blk.ffn.down_proj):
                    lin.weight = mx.random.normal(lin.weight.shape, scale=sigma_out)
        if self.lm_head is not None:
            self.lm_head.weight = mx.random.normal(self.lm_head.weight.shape, scale=0.001)

    def _decode_coda(self, h: mx.array, e: mx.array, v0: Optional[mx.array]) -> mx.array:
        x = h + self.skip_scale.astype(h.dtype) * e
        for blk in self.coda:
            x = blk(x, v0=v0, visit_idx=0)
        x = self.final_norm(x)
        if self.readout is not None:
            logits = self.readout(x[:, -1]).astype(mx.float32)
        elif self.lm_head is not None:
            logits = self.lm_head(x).astype(mx.float32)
        else:
            logits = self.embed_tokens.as_linear(x).astype(mx.float32)
        if self.cfg.logit_softcap > 0.0:
            cap = self.cfg.logit_softcap
            logits = cap * mx.tanh(logits / cap)
        return logits

    def forward_prelude(self, tokens: mx.array):
        h = self.embed_norm(self.embed_tokens(tokens) * math.sqrt(self.cfg.d_model))
        if self.smear_gate is not None:
            h_prev = mx.concatenate([mx.zeros_like(h[:, :1, :]), h[:, :-1, :]], axis=1)
            h = h + mx.tanh(self.smear_gate).astype(h.dtype) * h_prev
        v0 = None
        for i, blk in enumerate(self.prelude):
            if i == 0 and self.cfg.use_v0_residual:
                h, v0 = blk(h, v0=None, visit_idx=0, return_v=True)
            else:
                h = blk(h, v0=v0, visit_idx=0)
        return h, v0

    def forward_core_step(
        self,
        h: mx.array,
        e: mx.array,
        v0: Optional[mx.array],
        summaries: list[mx.array],
        step_idx: int,
    ):
        if step_idx > 0 and self.message_gate is not None:
            h = self.message_gate(h, summaries)
        new_summaries = [e]
        for blk in self.core:
            h = blk(h, v0=v0, visit_idx=step_idx)
            new_summaries.append(h)
        return h, new_summaries

    def __call__(
        self,
        tokens: mx.array,
        n_loops: int,
        return_all_exits: bool = False,
        k_bwd: int = 4,
    ):
        e, v0 = self.forward_prelude(tokens)
        h = e
        summaries = [e]
        exits = []
        detach_before = max(0, n_loops - k_bwd)

        for t in range(n_loops):
            if t == detach_before and detach_before > 0:
                h = mx.stop_gradient(h)
                summaries = [mx.stop_gradient(s) for s in summaries]
            h, summaries = self.forward_core_step(h, e, v0, summaries, step_idx=t)
            if return_all_exits or t == n_loops - 1:
                exits.append(self._decode_coda(h, e, v0))

        if return_all_exits:
            return exits, h
        return exits[-1], h

    def infer_adaptive(
        self,
        tokens: mx.array,
        max_loops: int = 4,
        min_loops: int = 1,
        mode: str = "margin",  # "margin", "kl", "state_delta", "fixed"
        threshold: float = 4.0,
        cos_threshold: float = 0.02,
        prefix: int = 0,
    ):
        """Zero-training Stage-2 adaptive halting with batch compaction (no collapse!)."""
        B = tokens.shape[0]
        e, v0 = self.forward_prelude(tokens)
        h = e
        summaries = [e]

        active_ids = np.arange(B)
        depths = np.empty(B, dtype=np.int32)
        out_chunks = []
        out_indices = []
        prev_probs = None
        prev_h = None

        for step in range(1, max_loops + 1):
            h, summaries = self.forward_core_step(h, e, v0, summaries, step_idx=step - 1)
            need_logits = (mode in ("margin", "kl")) or (step == max_loops)
            logits = self._decode_coda(h, e, v0) if need_logits else None

            if step == max_loops:
                halt = np.ones(len(active_ids), dtype=bool)
            elif step < min_loops:
                halt = np.zeros(len(active_ids), dtype=bool)
                if mode == "kl":
                    target_l = logits[:, prefix:] if logits.ndim == 3 else logits
                    prev_probs = mx.softmax(target_l, axis=-1)
            elif mode == "fixed":
                halt = np.zeros(len(active_ids), dtype=bool)
            elif mode == "margin":
                target_l = logits[:, prefix:] if logits.ndim == 3 else logits
                top2 = mx.topk(target_l, 2, axis=-1)
                margin = mx.abs(top2[..., 0] - top2[..., 1])
                if margin.ndim == 2:
                    margin = margin.mean(axis=-1)
                halt = np.asarray(margin) >= threshold
            elif mode == "kl":
                target_l = logits[:, prefix:] if logits.ndim == 3 else logits
                probs = mx.softmax(target_l, axis=-1)
                if prev_probs is None:
                    halt = np.zeros(len(active_ids), dtype=bool)
                else:
                    kl = mx.sum(
                        probs * (mx.log(mx.maximum(probs, 1e-8)) - mx.log(mx.maximum(prev_probs, 1e-8))),
                        axis=-1,
                    )
                    if kl.ndim == 2:
                        kl = kl.mean(axis=-1)
                    halt = np.asarray(kl) <= threshold
                prev_probs = probs
            elif mode == "state_delta":
                if prev_h is None:
                    halt = np.zeros(len(active_ids), dtype=bool)
                else:
                    dh = h.astype(mx.float32) - prev_h.astype(mx.float32)
                    rel = mx.linalg.norm(dh, axis=-1) / (mx.linalg.norm(prev_h.astype(mx.float32), axis=-1) + 1e-6)
                    cos_sim = mx.sum(h.astype(mx.float32) * prev_h.astype(mx.float32), axis=-1) / (
                        mx.linalg.norm(h.astype(mx.float32), axis=-1)
                        * mx.linalg.norm(prev_h.astype(mx.float32), axis=-1)
                        + 1e-6
                    )
                    rel_mean = rel[:, prefix:].mean(axis=-1) if prefix > 0 else rel.mean(axis=-1)
                    cos_delta = (1.0 - cos_sim[:, prefix:]).mean(axis=-1) if prefix > 0 else (1.0 - cos_sim).mean(axis=-1)
                    halt = (np.asarray(rel_mean) <= threshold) & (np.asarray(cos_delta) <= cos_threshold)
            else:
                raise ValueError(f"Unknown mode: {mode}")

            prev_h = h

            if halt.any():
                if logits is None:
                    logits = self._decode_coda(h, e, v0)
                idx_halt = mx.array(np.flatnonzero(halt).astype(np.int32))
                exited = logits if halt.all() else logits[idx_halt]
                out_chunks.append(exited)
                out_indices.extend(active_ids[halt].tolist())
                depths[active_ids[halt]] = step

            if halt.all():
                break

            if halt.any():
                keep = mx.array(np.flatnonzero(~halt).astype(np.int32))
                h = h[keep]
                e = e[keep]
                if v0 is not None:
                    v0 = v0[keep]
                summaries = [s[keep] for s in summaries]
                if prev_probs is not None:
                    prev_probs = prev_probs[keep]
                if prev_h is not None:
                    prev_h = prev_h[keep]
                active_ids = active_ids[~halt]

        all_logits = mx.concatenate(out_chunks, axis=0) if len(out_chunks) > 1 else out_chunks[0]
        if out_indices != list(range(B)):
            all_logits = all_logits[mx.array(np.argsort(out_indices).astype(np.int32))]
        return all_logits, depths

    def parameter_count(self) -> int:
        return sum(v.size for _, v in tree_flatten(self.trainable_parameters()))


def fixed_prior_multi_step_loss(
    model: MorphV2,
    tokens: mx.array,
    targets: mx.array,
    n_loops: int,
    prefix: int = 0,
    alpha_depth: float = 0.5,
    opd_weight: float = 0.0,
    k_bwd: int = 4,
) -> mx.array:
    """Stage-1 Fixed-Prior Multi-Step Loss with optional LoopOPD online self-distillation (E13 KEEP)."""
    exits, h_final = model(tokens, n_loops=n_loops, return_all_exits=True, k_bwd=k_bwd)
    raw_w = [math.exp(alpha_depth * (t + 1) / n_loops) for t in range(n_loops)]
    total_w = sum(raw_w)
    weights = [w / total_w for w in raw_w]

    loss = mx.array(0.0, dtype=mx.float32)
    for w, logits in zip(weights, exits):
        if logits.ndim == 3:
            ce = nn.losses.cross_entropy(logits[:, prefix:], targets, reduction="mean")
        else:
            ce = nn.losses.cross_entropy(logits, targets, reduction="mean")
        loss = loss + w * ce

    # Optional LoopOPD online self-distillation: stop_grad(exits[-1]) -> earlier exits 0..n_loops-2
    if opd_weight > 0.0 and n_loops >= 2:
        t_logits = exits[-1][:, prefix:] if exits[-1].ndim == 3 else exits[-1]
        p_t = mx.stop_gradient(mx.softmax(t_logits, axis=-1))
        log_pt = mx.log(mx.maximum(p_t, 1e-8))
        kd_acc = mx.array(0.0, dtype=mx.float32)
        for t in range(n_loops - 1):
            s_logits = exits[t][:, prefix:] if exits[t].ndim == 3 else exits[t]
            log_q = s_logits - mx.logsumexp(s_logits, axis=-1, keepdims=True)
            kd_acc = kd_acc + mx.mean(mx.sum(p_t * (log_pt - log_q), axis=-1))
        loss = loss + opd_weight * (kd_acc / float(n_loops - 1))

    # Fused FP32 z-loss on final pass
    if model.cfg.z_loss_weight > 0.0:
        final_logits = exits[-1][:, prefix:] if exits[-1].ndim == 3 else exits[-1]
        lse = mx.logsumexp(final_logits, axis=-1)
        loss = loss + model.cfg.z_loss_weight * mx.mean(lse * lse)

    if model.cfg.norm_reg_weight > 0.0:
        rms = mx.mean(h_final.astype(mx.float32) ** 2)
        loss = loss + model.cfg.norm_reg_weight * rms

    return loss


class LoopMTPHead(nn.Module):
    """Training-only 2-step LoopMTP lookahead projection (E13 KEEP; dropped at inference)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.mtp_norm = nn.RMSNorm(d_model, eps=1e-6)
        self.mtp_proj = nn.Linear(d_model, d_model, bias=False)
        self.mtp_proj.weight = mx.random.normal(self.mtp_proj.weight.shape, scale=0.02)

    def __call__(self, h_final: mx.array, model: MorphV2) -> mx.array:
        z = model.final_norm(self.mtp_proj(self.mtp_norm(h_final)))
        if model.lm_head is not None:
            return model.lm_head(z).astype(mx.float32)
        return model.embed_tokens.as_linear(z).astype(mx.float32)


def sample_deep_biased_k(rng: np.random.Generator, max_train_loops: int = 4) -> int:
    """Deep-biased Mixed-K (E13 KEEP): linearly ramps depth probability while always including K=1."""
    ks = np.arange(1, max_train_loops + 1, dtype=np.int32)
    probs = ks.astype(np.float64) / float(ks.sum())
    return int(rng.choice(ks, p=probs))


def sample_mixed_k(rng: np.random.Generator, max_train_loops: int = 4, tail_max: int = 6) -> int:
    """70% Uniform{1..max_train_loops} + 30% LogNormal-Poisson tail (always includes K=1)."""
    if rng.random() < 0.70 or tail_max <= max_train_loops:
        return int(rng.integers(1, max_train_loops + 1))
    sigma = 0.5
    mu = math.log(max_train_loops) - 0.5 * sigma * sigma
    lam = math.exp(float(rng.normal(mu, sigma)))
    return int(min(tail_max, 1 + rng.poisson(lam)))
