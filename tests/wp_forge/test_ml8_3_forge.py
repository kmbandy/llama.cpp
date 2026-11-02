"""CPU-only checks for the wp-forge ml8_3 path: a dense weight is written as
GGML_TYPE_ML8_3 with an [K/64, 8] F8_E4M3 sidecar, the packed bytes decode
to the quantized weights, routed experts are refused, and ml8_4 output on the
same input is unchanged.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "calibration"))

import gguf  # noqa: E402

from conversion.wp_forge import ggml_quant, ml8  # noqa: E402
from conversion.wp_forge.convert import Ml8Opts, convert  # noqa: E402
from conversion.wp_forge.rules import QuantRules, RulesError  # noqa: E402

GQT = gguf.GGMLQuantizationType
needs_lib = pytest.mark.skipif(not ggml_quant.lib_path().is_file(), reason="no build-hip libggml-base")

ROWS, K = 128, 256
SEED = 20261101


def _source(path: Path, with_experts: bool = False) -> dict[str, np.ndarray]:
    """Tiny qwen35-like GGUF. Returns the bf16-rounded f32 weights the forge reads."""
    rng = np.random.default_rng(SEED)
    w = {"blk.0.attn_qkv.weight": rng.standard_normal((ROWS, K)).astype(np.float32)}
    if with_experts:
        w["blk.0.ffn_gate_exps.weight"] = rng.standard_normal((4, 64, K)).astype(np.float32)
    wr = gguf.GGUFWriter(str(path), arch="qwen35")
    wr.add_block_count(1)
    ref = {}
    for k, v in w.items():
        bf = gguf.quantize(v, GQT.BF16)
        wr.add_tensor(k, bf, raw_dtype=GQT.BF16)
        ref[k] = gguf.dequantize(bf, GQT.BF16)
    wr.add_tensor("blk.0.attn_norm.weight", rng.standard_normal(K).astype(np.float32))
    wr.write_header_to_file()
    wr.write_kv_data_to_file()
    wr.write_tensors_to_file()
    wr.close()
    return ref


def _tensors(path: Path) -> dict[str, gguf.ReaderTensor]:
    return {t.name: t for t in gguf.GGUFReader(str(path)).tensors}


def _kronecker_for_qkv() -> "object":
    from convert_fp8_rotated import _group_seed, role_group_key
    from kronecker_rotation import KroneckerRotation, factor_for_dim, random_orthogonal

    a, b = factor_for_dim(K, max_b=1024)
    h_a = random_orthogonal(a, seed=_group_seed(0, 0, role_group_key("attn_qkv")))
    return KroneckerRotation(h_a=h_a, b_dim=b)


@needs_lib
def test_ml8_3_dense_type_size_and_sidecar(tmp_path: Path) -> None:
    src = tmp_path / "src.gguf"
    _source(src)
    out = tmp_path / "out.gguf"
    convert(f"gguf:{src}", out, QuantRules.parse({"default": "ml8_3"}), Ml8Opts(fit_rows=4096))
    t = _tensors(out)

    w = t["blk.0.attn_qkv.weight"]
    assert w.tensor_type == GQT.ML8_3
    n_bytes = ROWS * (K // 64) * 28
    assert int(np.asarray(w.data).nbytes) == n_bytes == ROWS * K // 64 * 28
    assert w.n_bytes == n_bytes

    cent = t["blk.0.attn_qkv.centroids"]
    assert cent.tensor_type == GQT.F8_E4M3
    assert np.asarray(cent.data).shape == (K // 64, 8)  # ggml ne = [8, K/64]
    assert list(cent.shape) == [8, K // 64]

    # same sidecar names as ml8_4; kronecker roles still carry rotation_h_a + rotation_meta
    assert t["blk.0.attn_qkv.rotation_h_a"].tensor_type == GQT.F32
    assert t["blk.0.attn_qkv.rotation_meta"].tensor_type == GQT.I32


@needs_lib
def test_ml8_3_unpack_lut_reproduces_quantized_weights(tmp_path: Path) -> None:
    from gguf_state import decode_centroids_fp8
    from ml8_to_gguf import unpack_ml8_3_blocks

    src = tmp_path / "src.gguf"
    ref = _source(src)
    out = tmp_path / "out.gguf"
    convert(f"gguf:{src}", out, QuantRules.parse({"default": "ml8_3"}), Ml8Opts(fit_rows=4096))
    t = _tensors(out)

    packed = np.asarray(t["blk.0.attn_qkv.weight"].data).reshape(ROWS, -1)
    idx, scl = unpack_ml8_3_blocks(packed)
    assert idx.shape == (ROWS, K) and int(idx.max()) <= 7
    cent = decode_centroids_fp8(np.asarray(t["blk.0.attn_qkv.centroids"].data).reshape(K // 64, 8))
    g = torch.arange(K) // 64
    w_hat = cent[g, torch.from_numpy(idx.astype(np.int64))] * torch.from_numpy(scl)[:, g]

    # the stored weights are the rotated source: undo the rotation and compare
    rot = _kronecker_for_qkv()
    back = rot.inverse(w_hat).numpy()
    src_w = ref["blk.0.attn_qkv.weight"]
    rel = np.linalg.norm(back - src_w) / np.linalg.norm(src_w)
    assert rel < 0.3, rel  # 8 levels per 64-group: coarser than ml8_4's 0.15 bound

    # the forge's direct quantizer gives the same bytes (no drift between entry points)
    p2, c2 = ml8.quantize_experts_ml8_3(src_w[None], rot, fit_rows=4096)
    assert np.array_equal(p2[0], packed)
    assert np.array_equal(c2[0], np.asarray(t["blk.0.attn_qkv.centroids"].data))


@needs_lib
def test_ml8_3_refuses_routed_experts(tmp_path: Path) -> None:
    src = tmp_path / "src.gguf"
    _source(src, with_experts=True)
    with pytest.raises(RulesError, match="no MoE layout"):
        convert(f"gguf:{src}", tmp_path / "out.gguf", QuantRules.parse({"default": "ml8_3"}),
                Ml8Opts(fit_rows=4096), dry_run=True)


@needs_lib
def test_ml8_4_unchanged_on_same_input(tmp_path: Path) -> None:
    src = tmp_path / "src.gguf"
    ref = _source(src)
    out = tmp_path / "out.gguf"
    convert(f"gguf:{src}", out, QuantRules.parse({"default": "ml8_4"}), Ml8Opts(fit_rows=4096))
    t = _tensors(out)

    w = t["blk.0.attn_qkv.weight"]
    assert w.tensor_type == GQT.ML8_4
    assert int(np.asarray(w.data).nbytes) == ROWS * (K // 64) * 36
    assert np.asarray(t["blk.0.attn_qkv.centroids"].data).shape == (K // 64, 16)

    rot = _kronecker_for_qkv()
    p_ref, c_ref = ml8.quantize_experts_ml8_4(ref["blk.0.attn_qkv.weight"][None], rot, fit_rows=4096)
    assert np.array_equal(p_ref[0], np.asarray(w.data).reshape(ROWS, -1))
    assert np.array_equal(c_ref[0], np.asarray(t["blk.0.attn_qkv.centroids"].data))
