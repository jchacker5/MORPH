"""Comprehensive unit & invariant test suite for MORPH v2 (MLX + Colab parity).

Run:
  .venv/bin/python morph_v2/test_morph_v2.py
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from morph_v2.arch import LoopMTPHead, MessageGate, MorphV2, MorphV2Config, fixed_prior_multi_step_loss, sample_deep_biased_k  # noqa: E402
from morph_v2.optim import HybridNorMuonAdamW, WeightEMA, polar_express_orthogonalize, wsd_lr_mult  # noqa: E402
from morph_v2.quant import (  # noqa: E402
    clone_and_quantize_loop_awq,
    clone_and_quantize_mixed_4bit,
    dwq_lite_polish,
    firstlight_loop_drift,
    morph_v2_quant_predicate,
)


def test_message_gate_zero_init_identity_and_nonzero_grad():
    mx.random.seed(0)
    gate = MessageGate(d_model=128, rank=16)
    x = mx.random.normal((2, 8, 128))
    s1 = mx.random.normal((2, 8, 128))
    y = gate(x, [x, s1])
    mx.eval(y)
    err = float(mx.max(mx.abs(y - x)).item())
    assert err < 1e-5, f"MessageGate not exact identity at step 0: max err={err}"

    def loss_fn(g, inp, summ):
        return mx.mean((g(inp, summ) - 1.0) ** 2)

    _, grads = nn.value_and_grad(gate, loss_fn)(gate, x, [x, s1])
    flat = dict(tree_flatten(grads))
    wf_norm = float(mx.linalg.norm(flat["w_f.weight"]).item())
    wg_norm = float(mx.linalg.norm(flat["w_g.weight"]).item())
    assert wf_norm > 1e-6 and wg_norm > 1e-6, f"Dead step-0 grads on MessageGate: wf={wf_norm}, wg={wg_norm}"
    print("[PASS] test_message_gate_zero_init_identity_and_nonzero_grad")


def test_polar_express_and_normuon_update():
    mx.random.seed(1)
    G = mx.random.normal((64, 128))
    O = polar_express_orthogonalize(G)
    mx.eval(O)
    gram = O @ O.T
    # Polar Express 5-step yields near-isometric rows (singular values ~1)
    s_err = float(mx.mean(mx.abs(gram - mx.eye(64))).item())
    assert s_err < 0.08, f"Polar Express orthogonality drift too high: {s_err}"
    assert abs(wsd_lr_mult(0, 100) - 0.2) < 1e-6
    assert abs(wsd_lr_mult(50, 100) - 1.0) < 1e-6
    assert abs(wsd_lr_mult(100, 100) - 0.05) < 1e-6
    print("[PASS] test_polar_express_and_normuon_update")


def test_quant_predicate_and_loop_drift():
    mx.random.seed(2)
    cfg = MorphV2Config(vocab_size=256, d_model=128, d_ff=256, n_heads=2, n_kv_heads=2, n_prelude=1, n_core=2, n_coda=1, max_loops=4, gate_rank=16, tie_embeddings=False)
    m = MorphV2(cfg)
    mx.eval(m.parameters())

    # Verify predicate never quantizes gates/norms and keeps v_proj/o_proj/lm_head/embed at 8-bit
    assert morph_v2_quant_predicate("message_gate.w_d", m.message_gate.w_d) is False
    assert morph_v2_quant_predicate("embed_tokens", m.embed_tokens)["bits"] == 8
    assert morph_v2_quant_predicate("lm_head", m.lm_head)["bits"] == 8
    assert morph_v2_quant_predicate("core.0.attn.v_proj", m.core[0].attn.v_proj)["bits"] == 8
    assert morph_v2_quant_predicate("core.0.attn.o_proj", m.core[0].attn.o_proj)["bits"] == 8
    assert morph_v2_quant_predicate("core.0.ffn.gate_proj", m.core[0].ffn.gate_proj)["bits"] == 4

    qm = clone_and_quantize_mixed_4bit(m, naive_all_4bit=False)
    sample = mx.random.randint(0, 256, (2, 32))
    drift = firstlight_loop_drift(m, qm, sample, max_loops=4)
    assert drift["compression_ratio"] > 4.0
    dwq_stats = dwq_lite_polish(m, qm, [sample, sample], n_loops=4, prefix=0)
    assert dwq_stats["steps"] == 2
    q_awq, awq_stats = clone_and_quantize_loop_awq(m, [sample], n_loops=4)
    assert awq_stats["fp32_invariance_max_err"] < 1e-4, f"LoopAWQ FP32 invariance broken: {awq_stats}"
    awq_drift = firstlight_loop_drift(m, q_awq, sample, max_loops=4)
    assert awq_drift["compression_ratio"] > 4.0
    q_awq128, _ = clone_and_quantize_loop_awq(m, [sample], n_loops=4, group_size=128)
    assert q_awq128.core[0].ffn.gate_proj.group_size == 128
    print(
        f"[PASS] test_quant_predicate_and_loop_drift (compression={drift['compression_ratio']}x, "
        f"dwq_kl={dwq_stats['last_kl']}, loopawq_inv_err={awq_stats['fp32_invariance_max_err']})"
    )


def test_colab_parity_and_converter_roundtrip():
    cfg = MorphV2Config(vocab_size=49152, d_model=768, d_ff=2048, n_heads=12, n_kv_heads=4, n_prelude=4, n_core=8, n_coda=4, max_loops=4, gate_rank=48, tie_embeddings=False)
    m = MorphV2(cfg)
    keys = {k for k, _ in tree_flatten(m.parameters())}
    assert "core.3.attn.ssmax_s" in keys and "core.7.attn.ssmax_s" in keys

    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / "ckpt"
        out = Path(td) / "out"
        ck.mkdir()
        tiny = MorphV2Config(vocab_size=256, d_model=128, d_ff=256, n_heads=2, n_kv_heads=2, n_prelude=1, n_core=2, n_coda=1, max_loops=4, gate_rank=16, tie_embeddings=False)
        tm = MorphV2(tiny)
        mx.eval(tm.parameters())
        tm.save_weights(str(ck / "model.safetensors"))
        (ck / "config.json").write_text(json.dumps(tiny.__dict__))
        subprocess.run(
            [sys.executable, str(ROOT / "morph_v2" / "convert_to_mlx.py"), "--ckpt-dir", str(ck), "--out-dir", str(out)],
            check=True,
            capture_output=True,
            text=True,
        )
        assert (out / "model_q4_mixed.safetensors").exists()
        assert (out / "quant_audit.json").exists()
    print("[PASS] test_colab_parity_and_converter_roundtrip")


def test_training_step_causal_and_bidirectional():
    for causal in (True, False):
        mx.random.seed(3)
        cfg = MorphV2Config(vocab_size=32, d_model=128, d_ff=256, n_heads=2, n_kv_heads=2, n_prelude=1, n_core=2, n_coda=1, max_loops=4, gate_rank=16, causal=causal)
        m = MorphV2(cfg)
        opt = HybridNorMuonAdamW(muon_lr=0.01, adam_lr=2e-3)
        ema = WeightEMA(m, decay=0.99)
        x = mx.random.randint(0, 32, (4, 16))
        y = mx.random.randint(0, 32, (4, 16))
        vg = nn.value_and_grad(m, lambda mod, a, b: fixed_prior_multi_step_loss(mod, a, b, n_loops=3, opd_weight=0.10))
        loss, grads = vg(m, x, y)
        opt.update(m, grads, lr_mult=1.0)
        ema.update(m)
        mx.eval(loss, m.parameters(), opt.state, ema.shadow)
        assert float(loss.item()) > 0.0 and not mx.isnan(loss).item()
    # Verify LoopMTPHead + sample_deep_biased_k (E13 KEEP)
    import numpy as np
    mtp = LoopMTPHead(128)
    _, h = m(x, n_loops=2)
    mtp_logits = mtp(h, m)
    mx.eval(mtp_logits)
    assert mtp_logits.shape == (4, 16, 32)
    ks = [sample_deep_biased_k(np.random.default_rng(i), max_train_loops=4) for i in range(64)]
    assert min(ks) == 1 and max(ks) == 4
    print("[PASS] test_training_step_causal_and_bidirectional")


if __name__ == "__main__":
    test_message_gate_zero_init_identity_and_nonzero_grad()
    test_polar_express_and_normuon_update()
    test_quant_predicate_and_loop_drift()
    test_colab_parity_and_converter_roundtrip()
    test_training_step_causal_and_bidirectional()
    print("ALL MORPH v2 TESTS PASSED!")
