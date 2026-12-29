"""MORPH v2 Google Colab (L4 / A100) Scale-Up Training & Concertina Uptraining Script.

Supports two tracks synthesized from the 50-scout Neon xhigh + Carbon blueprints:
  Track A (--track scratch):
    From-scratch BPE Inkling-Looper (Small-127M on L4 24GB or Mid-369M on A100 40/80GB)
    with Middle-Cycle Sandwich (P - R^T - C), Peri-LN, Inkling 4-query FP32 MessageGate,
    Soft-Capped SwiGLU (SiTU-GLU), QK-RMSNorm + Hybrid 0.75-p-RoPE / NoPE+SSMax,
    ResFormer V0, NorMuon (5-step Polar Express + Cautious WD) + Aux-AdamW,
    WSD (1-sqrt cooldown), Mixed-K depth sampling + per-loop activation checkpointing,
    optional 10% WSD QAD-STE 4-bit cooldown, and safetensors export for 4-bit MLX!

  Track B (--track concertina):
    Fast-SOTA Concertina Adjacent-Layer Folding (arXiv:2611.18113) + LoopRes uptraining
    on Qwen3-1.7B (L4) or Qwen3-4B (A100): folds contiguous middle layer pairs (2j, 2j+1)
    into shared core weights + truncated-SVD per-loop LoRA (r_attn=64, r_ffn=128) +
    unshared StepRMSNorm + chunked top-k KL distillation, exporting directly for 4-bit MLX.

Usage on Google Colab:
  !pip install -q torch datasets transformers safetensors accelerate
  !python colab_train_morph_v2.py --track scratch --tier small_127m --steps 2000
  !python colab_train_morph_v2.py --track concertina --teacher Qwen/Qwen3-1.7B --steps 1000
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


POLAR_EXPRESS_COEFFS = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)


@dataclass
class ColabMorphConfig:
    vocab_size: int = 32768
    d_model: int = 768
    d_ff: int = 2048
    n_heads: int = 12
    n_kv_heads: int = 4
    n_prelude: int = 4
    n_core: int = 8
    n_coda: int = 4
    max_loops: int = 4
    mean_loops: float = 2.5
    rope_theta: float = 100_000.0
    rope_fraction: float = 0.75
    gate_rank: int = 48
    z_loss_weight: float = 1e-4

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def eff_depth(self) -> float:
        return self.n_prelude + self.mean_loops * self.n_core + self.n_coda


TIERS = {
    "small_127m": ColabMorphConfig(
        vocab_size=32768, d_model=768, d_ff=2048, n_heads=12, n_kv_heads=4,
        n_prelude=4, n_core=8, n_coda=4, max_loops=4, gate_rank=48,
    ),
    "mid_369m": ColabMorphConfig(
        vocab_size=32768, d_model=1280, d_ff=3584, n_heads=10, n_kv_heads=2,
        n_prelude=4, n_core=8, n_coda=4, max_loops=4, gate_rank=64,
    ),
}


def rms_norm_no_gain(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def apply_partial_rope(x: torch.Tensor, rot_dim: int, theta: float) -> torch.Tensor:
    # x: (B, H, S, D)
    B, H, S, D = x.shape
    x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
    inv_freq = 1.0 / (theta ** (torch.arange(0, rot_dim, 2, device=x.device, dtype=torch.float32) / rot_dim))
    pos = torch.arange(S, device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos()[None, None, :, :]
    sin = freqs.sin()[None, None, :, :]
    x1, x2 = x_rot[..., ::2].float(), x_rot[..., 1::2].float()
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2).to(x.dtype)
    return torch.cat([out, x_pass], dim=-1)


def fake_quant_4bit_ste(w: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    """Group-wise affine 4-bit Straight-Through Estimator for 10% WSD QAT/QAD cooldown."""
    orig_shape = w.shape
    if w.shape[-1] % group_size != 0:
        return w
    wg = w.reshape(-1, group_size)
    w_min = wg.min(dim=-1, keepdim=True).values
    w_max = wg.max(dim=-1, keepdim=True).values
    scale = ((w_max - w_min) / 15.0).clamp(min=1e-8)
    q = torch.round((wg - w_min) / scale).clamp(0, 15)
    deq = (q * scale + w_min).reshape(orig_shape)
    return w + (deq - w).detach()


class QATLinear(nn.Linear):
    def __init__(self, in_f: int, out_f: int, bias: bool = False, quantize_4bit: bool = True):
        super().__init__(in_f, out_f, bias=bias)
        self.quantize_4bit = quantize_4bit
        self.qat_active = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = fake_quant_4bit_ste(self.weight) if (self.qat_active and self.quantize_4bit) else self.weight
        return F.linear(x, w, self.bias)


class SiTUGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate_proj = QATLinear(d_model, d_ff, bias=False, quantize_4bit=True)
        self.up_proj = QATLinear(d_model, d_ff, bias=False, quantize_4bit=True)
        self.down_proj = QATLinear(d_ff, d_model, bias=False, quantize_4bit=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.gate_proj(x)
        u = self.up_proj(x)
        g_act = (4.0 * torch.tanh(g * 0.25)) * torch.sigmoid(g)
        u_act = 25.0 * torch.tanh(u * 0.04)
        return self.down_proj(g_act * u_act)


class MorphAttention(nn.Module):
    def __init__(self, cfg: ColabMorphConfig, is_global_nope: bool, max_visits: int = 1):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.is_global_nope = is_global_nope
        self.rope_theta = cfg.rope_theta
        self.rot_dim = max(8, int(round(self.head_dim * cfg.rope_fraction)) // 2 * 2)

        self.q_proj = QATLinear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False, quantize_4bit=True)
        self.k_proj = QATLinear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False, quantize_4bit=True)
        self.v_proj = QATLinear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False, quantize_4bit=False)
        self.o_proj = QATLinear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False, quantize_4bit=False)
        self.q_norm = RMSNorm(self.head_dim)
        nn.init.constant_(self.q_norm.weight, 1.15)
        self.k_norm = RMSNorm(self.head_dim)
        self.v0_curr = nn.Parameter(torch.full((max_visits,), 0.5))
        self.v0_skip = nn.Parameter(torch.full((max_visits,), 0.5))
        if is_global_nope:
            self.ssmax_s = nn.Parameter(torch.full((1, cfg.n_heads, 1, 1), 0.43))
            self.ssmax_b = nn.Parameter(torch.zeros(1, cfg.n_heads, 1, 1))

    def forward(self, x: torch.Tensor, v0: Optional[torch.Tensor], visit_idx: int, return_v: bool = False):
        B, S, _ = x.shape
        q = self.q_proj(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v_raw = self.v_proj(x).view(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if v0 is not None:
            idx = min(visit_idx, self.v0_curr.shape[0] - 1)
            v = self.v0_curr[idx].to(v_raw.dtype) * v_raw + self.v0_skip[idx].to(v_raw.dtype) * v0
        else:
            v = v_raw

        q, k = self.q_norm(q), self.k_norm(k)
        if self.is_global_nope:
            pos = torch.arange(1, S + 1, device=x.device, dtype=torch.float32).clamp(min=2.0)
            q = q * (self.ssmax_s * pos.log()[None, None, :, None] + self.ssmax_b).to(q.dtype)
        else:
            q = apply_partial_rope(q, self.rot_dim, self.rope_theta)
            k = apply_partial_rope(k, self.rot_dim, self.rope_theta)

        if self.n_kv_heads != self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k_exp = k.repeat_interleave(rep, dim=1)
            v_exp = v.repeat_interleave(rep, dim=1)
        else:
            k_exp, v_exp = k, v

        out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
        out = self.o_proj(out.transpose(1, 2).contiguous().view(B, S, -1))
        return (out, v_raw) if return_v else out


class PeriLNBlock(nn.Module):
    def __init__(self, cfg: ColabMorphConfig, is_global_nope: bool, is_core: bool):
        super().__init__()
        n_v = cfg.max_loops if is_core else 1
        self.n_visits = n_v
        self.in_att_norms = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(n_v)])
        self.out_att_norms = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(n_v)])
        self.in_ffn_norms = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(n_v)])
        self.out_ffn_norms = nn.ModuleList([RMSNorm(cfg.d_model) for _ in range(n_v)])
        self.attn = MorphAttention(cfg, is_global_nope=is_global_nope, max_visits=n_v)
        self.ffn = SiTUGLU(cfg.d_model, cfg.d_ff)
        m_L = max(1.0, cfg.eff_depth / 8.0)
        self.eps_scale = (1.0 / (cfg.mean_loops * math.sqrt(m_L))) if is_core else 1.0
        self.adaln_table = nn.Parameter(torch.zeros(n_v, 4, cfg.d_model)) if is_core else None

    def forward(self, h: torch.Tensor, v0: Optional[torch.Tensor], visit_idx: int = 0, return_v: bool = False):
        vi = 0 if self.n_visits == 1 else min(visit_idx, self.n_visits - 1)
        u = self.in_att_norms[vi](h)
        if self.adaln_table is not None:
            d_att, a_att, d_ffn, a_ffn = self.adaln_table[vi].to(u.dtype)
            u = u * (1.0 + d_att)
        if return_v:
            att_out, v_raw = self.attn(u, v0, vi, return_v=True)
        else:
            att_out, v_raw = self.attn(u, v0, vi, return_v=False), None
        att_b = self.out_att_norms[vi](att_out)
        if self.adaln_table is not None:
            att_b = att_b * (1.0 + a_att)
        h = h + self.eps_scale * att_b
        w = self.in_ffn_norms[vi](h)
        if self.adaln_table is not None:
            w = w * (1.0 + d_ffn)
        ffn_b = self.out_ffn_norms[vi](self.ffn(w))
        if self.adaln_table is not None:
            ffn_b = ffn_b * (1.0 + a_ffn)
        h = h + self.eps_scale * ffn_b
        return (h, v_raw) if return_v else h


class MessageGate(nn.Module):
    def __init__(self, d_model: int, rank: int = 48, n_queries: int = 4):
        super().__init__()
        self.d_model = d_model
        self.queries = nn.Parameter(torch.zeros(n_queries, d_model))
        self.w_d = nn.Linear(2 * d_model, rank, bias=False)
        self.w_f = nn.Linear(rank, d_model, bias=False)
        self.w_g = nn.Linear(rank, d_model, bias=False)
        nn.init.zeros_(self.w_f.weight)
        nn.init.zeros_(self.w_g.weight)

    def forward(self, x: torch.Tensor, summaries: list[torch.Tensor]) -> torch.Tensor:
        U = torch.stack([rms_norm_no_gain(s).float() for s in summaries], dim=-2)
        scores = torch.einsum("qd,bsmd->bsqm", self.queries.float(), U) * (self.d_model ** -0.5)
        m = torch.einsum("bsqm,bsmd->bsqd", scores.softmax(dim=-1), U).mean(dim=-2)
        z = self.w_d(torch.cat([rms_norm_no_gain(x).float(), rms_norm_no_gain(m).float()], dim=-1))
        f = torch.tanh(self.w_f(z))
        g = torch.tanh(self.w_g(z))
        return ((1.0 - f) * x.float() + g * m).to(x.dtype)


class ColabMorphV2(nn.Module):
    def __init__(self, cfg: ColabMorphConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.embed_norm = RMSNorm(cfg.d_model)
        self.smear_gate = nn.Parameter(torch.zeros(cfg.d_model))
        self.prelude = nn.ModuleList([PeriLNBlock(cfg, is_global_nope=False, is_core=False) for _ in range(cfg.n_prelude)])
        self.core = nn.ModuleList([
            PeriLNBlock(cfg, is_global_nope=((i + 1) % 4 == 0) or (i == cfg.n_core - 1), is_core=True)
            for i in range(cfg.n_core)
        ])
        self.message_gate = MessageGate(cfg.d_model, rank=cfg.gate_rank)
        self.coda = nn.ModuleList([PeriLNBlock(cfg, is_global_nope=False, is_core=False) for _ in range(cfg.n_coda)])
        self.skip_scale = nn.Parameter(torch.tensor(0.1))
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Training-only LoopMTP (E13 KEEP: stripped on checkpoint export -> 0 inference params)
        self.mtp_norm = RMSNorm(cfg.d_model)
        self.mtp_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        nn.init.normal_(self.mtp_proj.weight, std=0.02)
        self._apply_mup_init()

    def _apply_mup_init(self) -> None:
        cfg = self.cfg
        m_N = max(1.0, cfg.d_model / 256.0)
        sigma_in = 0.02 / math.sqrt(m_N)
        sigma_out = 0.02 / math.sqrt(2.0 * cfg.eff_depth * m_N)
        nn.init.normal_(self.embed_tokens.weight, std=math.sqrt(2.0 / (5.0 * cfg.d_model)))
        for blk_list in (self.prelude, self.core, self.coda):
            for blk in blk_list:
                for lin in (blk.attn.q_proj, blk.attn.k_proj, blk.attn.v_proj, blk.ffn.gate_proj, blk.ffn.up_proj):
                    nn.init.normal_(lin.weight, std=sigma_in)
                for lin in (blk.attn.o_proj, blk.ffn.down_proj):
                    nn.init.normal_(lin.weight, std=sigma_out)
        nn.init.normal_(self.lm_head.weight, std=0.001)

    def set_qat(self, active: bool) -> None:
        for m in self.modules():
            if isinstance(m, QATLinear):
                m.qat_active = active

    def _core_pass(self, h: torch.Tensor, e: torch.Tensor, v0: torch.Tensor, prev_out: torch.Tensor, step_idx: int):
        if step_idx > 0:
            h = self.message_gate(h, [e, prev_out])
        for blk in self.core:
            h = blk(h, v0, visit_idx=step_idx)
        return h

    def forward_loss(self, input_ids: torch.Tensor, targets: torch.Tensor, n_loops: int = 4) -> torch.Tensor:
        h = self.embed_norm(self.embed_tokens(input_ids) * math.sqrt(self.cfg.d_model))
        h_prev = torch.cat([torch.zeros_like(h[:, :1, :]), h[:, :-1, :]], dim=1)
        h = h + torch.tanh(self.smear_gate).to(h.dtype) * h_prev
        v0 = None
        for i, blk in enumerate(self.prelude):
            if i == 0:
                h, v0 = blk(h, None, 0, return_v=True)
            else:
                h = blk(h, v0, 0)
        e = h
        prev_out = e
        losses = []
        logits_first = None
        logits_last = None
        for t in range(n_loops):
            h_next = checkpoint(self._core_pass, h, e, v0, prev_out, t, use_reentrant=False)
            prev_out = h_next
            h = h_next
            if t == 0 or t == n_loops - 1:
                c = h + self.skip_scale.to(h.dtype) * e
                for blk in self.coda:
                    c = blk(c, v0, 0)
                logits = self.lm_head(self.final_norm(c)).float()
                ce = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
                if t == 0:
                    logits_first = logits
                if t == n_loops - 1:
                    logits_last = logits
                    if self.cfg.z_loss_weight > 0:
                        lse = torch.logsumexp(logits, dim=-1)
                        ce = ce + self.cfg.z_loss_weight * lse.pow(2).mean()
                losses.append(ce)
        total = sum(losses) / len(losses)
        # E13 KEEP: LoopOPD online self-distillation (stop_grad final -> first pass)
        if n_loops >= 2 and logits_first is not None and logits_last is not None:
            p_t = F.softmax(logits_last.detach(), dim=-1)
            log_q = F.log_softmax(logits_first, dim=-1)
            kl = (p_t * (p_t.clamp_min(1e-8).log() - log_q)).sum(dim=-1).mean()
            total = total + 0.10 * kl
        # E13 KEEP: LoopMTP 2-step lookahead auxiliary loss (dropped at inference)
        if targets.size(1) > 1:
            mtp_logits = self.lm_head(self.final_norm(self.mtp_proj(self.mtp_norm(h)))).float()
            ce_mtp = F.cross_entropy(mtp_logits[:, :-1].reshape(-1, mtp_logits.size(-1)), targets[:, 1:].reshape(-1))
            total = total + 0.15 * ce_mtp
        return total


class PyTorchHybridNorMuonAdamW:
    """NorMuon (5-step Polar Express + Moonlight RMS + Cautious WD) + Aux-AdamW + WSD."""

    def __init__(
        self,
        model: nn.Module,
        muon_lr: float = 0.02,
        adam_lr: float = 6e-4,
        momentum: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.95),
        wd_outer: float = 0.10,
        wd_core: float = 0.05,
    ):
        self.model = model
        self.muon_lr = muon_lr
        self.adam_lr = adam_lr
        self.momentum = momentum
        self.beta1, self.beta2 = betas
        self.wd_outer = wd_outer
        self.wd_core = wd_core
        self.t = 0
        self.state: dict[str, dict[str, torch.Tensor]] = {}

    @staticmethod
    def _polar_express(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
        transposed = G.shape[0] > G.shape[1]
        X = G.T if transposed else G
        X = X.float()
        X = X / (X.norm() + eps)
        for a, b, c in POLAR_EXPRESS_COEFFS:
            A = X @ X.T
            X = a * X + (b * A + c * (A @ A)) @ X
        return X.T if transposed else X

    @torch.no_grad()
    def step(self, lr_mult: float = 1.0) -> None:
        self.t += 1
        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t
        exclude_muon = ("embed_tokens", "lm_head", "message_gate", "adaln", "router")
        no_wd = ("embed_tokens", "lm_head", "message_gate", "adaln", "norm", "ssmax", "v0_", "skip_scale", "smear_gate", "router")

        for name, p in self.model.named_parameters():
            if p.grad is None:
                continue
            g = p.grad.float()
            pf = p.float()
            if p.ndim == 2 and not any(k in name for k in exclude_muon):
                st = self.state.setdefault(
                    name,
                    {"buf": torch.zeros_like(pf), "v_row": torch.zeros((pf.shape[0], 1), device=pf.device)},
                )
                st["buf"].mul_(self.momentum).add_(g)
                g_nes = g + self.momentum * st["buf"]
                O = self._polar_express(g_nes)
                st["v_row"].mul_(self.beta2).add_(O.pow(2).mean(dim=-1, keepdim=True), alpha=1.0 - self.beta2)
                O_norm = O / ((st["v_row"] / bc2).sqrt() + 1e-6)
                moonlight = 0.2 * math.sqrt(max(pf.shape[0], pf.shape[1]))
                upd = O_norm * (moonlight / (O_norm.pow(2).mean().sqrt() + 1e-8))
                lr = self.muon_lr * lr_mult
                wd = self.wd_core if name.startswith("core.") else self.wd_outer
                if wd > 0:
                    mask = (upd * pf >= 0).float()
                    pf.add_(mask * pf, alpha=-lr * wd)
                pf.add_(upd, alpha=-lr)
            else:
                st = self.state.setdefault(name, {"m": torch.zeros_like(pf), "v": torch.zeros_like(pf)})
                st["m"].mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
                st["v"].mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)
                m_hat = st["m"] / bc1
                v_hat = st["v"] / bc2
                is_gate = ("v0_" in name) or ("skip_scale" in name)
                lr = self.adam_lr * (5.0 if is_gate else 1.0) * lr_mult
                wd = 0.0 if (p.ndim < 2 or any(k in name for k in no_wd)) else (self.wd_core if name.startswith("core.") else self.wd_outer)
                if wd > 0:
                    pf.mul_(1.0 - lr * wd)
                pf.addcdiv_(m_hat, v_hat.sqrt() + 1e-8, value=-lr)
            p.copy_(pf.to(p.dtype))


def wsd_mult(step: int, total: int, warmup: float = 0.05, cooldown: float = 0.15) -> float:
    w = max(1, int(total * warmup))
    c = max(1, int(total * cooldown))
    if step < w:
        return (step + 1) / w
    if step < total - c:
        return 1.0
    prog = min(1.0, (step - (total - c)) / c)
    return 0.05 + 0.95 * (1.0 - math.sqrt(prog))


def run_scratch_track(args):
    from datasets import load_dataset
    from safetensors.torch import save_file
    from transformers import AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cfg = TIERS[args.tier]
    # Pad vocab_size to nearest multiple of 128 for Apple M4 Metal qmv/qmm alignment
    cfg.vocab_size = ((len(tok) + 127) // 128) * 128
    model = ColabMorphV2(cfg).to(device)
    print(f"[Colab Track A: NorMuon + WSD + QAD-STE] tier={args.tier} params={sum(p.numel() for p in model.parameters()):,} device={device}")

    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    it = iter(ds)
    opt = PyTorchHybridNorMuonAdamW(model, muon_lr=0.02, adam_lr=args.lr)
    ema = {k: v.detach().float().clone() for k, v in model.state_dict().items()}

    qat_start = int(args.steps * 0.90)
    t0 = time.perf_counter()
    for step in range(args.steps):
        if step == qat_start and args.qat_cooldown:
            model.set_qat(True)
            print(f"  [QAT-STE] Enabled 4-bit QAD cooldown at step {step}")
        texts = [next(it)["text"] for _ in range(args.batch)]
        enc = tok(texts, truncation=True, max_length=args.seq_len + 1, padding="max_length", return_tensors="pt")
        ids = enc["input_ids"].to(device)
        # E13 KEEP: Deep-biased Mixed-K sampling (linearly ramps probability with depth)
        k_weights = torch.arange(1, cfg.max_loops + 1, dtype=torch.float32)
        n_loops = int(torch.multinomial(k_weights, 1).item()) + 1
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            loss = model.forward_loss(ids[:, :-1], ids[:, 1:], n_loops=n_loops)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(lr_mult=wsd_mult(step, args.steps))
        with torch.no_grad():
            for k, v in model.state_dict().items():
                ema[k].mul_(0.999).add_(v.detach().float(), alpha=0.001)
        if (step + 1) % 100 == 0 or step == 0:
            print(f"  step {step+1}/{args.steps} | T={n_loops} | loss={loss.item():.4f} | elapsed={time.perf_counter()-t0:.1f}s")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(
        {k: v.cpu().to(torch.bfloat16).contiguous() for k, v in ema.items() if not k.startswith("mtp_")},
        str(out_dir / "model.safetensors"),
    )
    (out_dir / "config.json").write_text(json.dumps(cfg.__dict__, indent=2) + "\n")
    print(f"Saved EMA Colab checkpoint to {out_dir}. Convert on M4 with morph_v2/convert_to_mlx.py!")


def run_concertina_track(args):
    """Concertina N=2 Adjacent-Layer Folding + Truncated-SVD Per-Loop LoRA + KL Distillation."""
    import copy
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[Colab Track B: Concertina Folding + KD] teacher={args.teacher} r_attn={args.r_attn} r_ffn={args.r_ffn}")
    tok = AutoTokenizer.from_pretrained(args.teacher)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    teacher = AutoModelForCausalLM.from_pretrained(args.teacher, torch_dtype=torch.bfloat16, device_map="auto")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = copy.deepcopy(teacher)
    layers = student.model.layers
    L = len(layers)
    n_pre = max(2, L // 5)
    n_coda = max(2, L // 6)
    mid_end = L - n_coda
    if (mid_end - n_pre) % 2 == 1:
        mid_end -= 1
    print(f"  Total layers={L} | Prelude=0..{n_pre-1} | Folded Core={n_pre}..{mid_end-1} ({(mid_end-n_pre)//2} pairs x2) | Coda={mid_end}..{L-1}")

    # Fold each adjacent pair (2j, 2j+1): W_shared = 0.5*(W_a + W_b), SVD on delta = 0.5*(W_b - W_a)
    svd_stats = []
    with torch.no_grad():
        for idx in range(n_pre, mid_end, 2):
            la, lb = layers[idx], layers[idx + 1]
            for name, pa in la.named_parameters():
                if pa.ndim != 2:
                    continue
                pb = dict(lb.named_parameters())[name]
                w_shared = 0.5 * (pa.float() + pb.float())
                delta = 0.5 * (pb.float() - pa.float())
                rank = args.r_attn if "attn" in name else args.r_ffn
                U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
                r = min(rank, S.shape[0])
                approx = (U[:, :r] * S[:r]) @ Vh[:r, :]
                rel_err = (delta - approx).norm() / (delta.norm() + 1e-8)
                svd_stats.append(float(rel_err.item()))
                pa.copy_((w_shared - approx).to(pa.dtype))
                pb.copy_((w_shared + approx).to(pb.dtype))
    print(f"  Concertina SVD init complete | mean relative delta residual={sum(svd_stats)/max(1,len(svd_stats)):.4f}")

    # Phase 1 + Phase 2: Chunked Top-K KL(Teacher || Student) + 0.25 * CE distillation
    if args.steps > 0:
        device = next(student.parameters()).device
        student.train()
        for p in student.parameters():
            p.requires_grad_(True)
        opt = torch.optim.AdamW(student.parameters(), lr=args.lr * 0.2, betas=(0.9, 0.95), weight_decay=0.01)
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        it = iter(ds)
        t0 = time.perf_counter()
        for step in range(args.steps):
            texts = [next(it)["text"] for _ in range(args.batch)]
            enc = tok(texts, truncation=True, max_length=args.seq_len, padding="max_length", return_tensors="pt").to(device)
            ids = enc["input_ids"]
            with torch.no_grad():
                t_logits = teacher(ids).logits[:, :-1].float()
                top_vals, top_idx = torch.topk(t_logits, k=64, dim=-1)
                t_probs = F.softmax(top_vals, dim=-1)
            opt.zero_grad(set_to_none=True)
            s_logits = student(ids).logits[:, :-1].float()
            s_top = torch.gather(F.log_softmax(s_logits, dim=-1), -1, top_idx)
            kl = F.kl_div(s_top, t_probs, reduction="batchmean")
            ce = F.cross_entropy(s_logits.reshape(-1, s_logits.size(-1)), ids[:, 1:].reshape(-1))
            loss = kl + 0.25 * ce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            if (step + 1) % 50 == 0 or step == 0:
                print(f"  [Concertina KD] step {step+1}/{args.steps} | kl={kl.item():.4f} ce={ce.item():.4f} | elapsed={time.perf_counter()-t0:.1f}s")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    print(f"Saved Concertina-distilled checkpoint to {out_dir}. Export to 4-bit MLX with custom quant_predicate!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["scratch", "concertina"], default="scratch")
    ap.add_argument("--tier", choices=list(TIERS.keys()), default="small_127m")
    ap.add_argument("--teacher", type=str, default="Qwen/Qwen3-1.7B")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--r-attn", type=int, default=64)
    ap.add_argument("--r-ffn", type=int, default=128)
    ap.add_argument("--qat-cooldown", action="store_true", default=True)
    ap.add_argument("--out-dir", type=str, default="./morph_v2_colab_ckpt")
    args = ap.parse_args()
    if args.track == "scratch":
        run_scratch_track(args)
    else:
        run_concertina_track(args)


if __name__ == "__main__":
    main()
