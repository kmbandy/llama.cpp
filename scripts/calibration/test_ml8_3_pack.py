#!/usr/bin/env python3
"""Tests for ml8-3 (GGML_TYPE_ML8_3): packer, GGUF converter, --bits calibration plumbing.

CPU only. Run from the worktree root:
    PYTHONPATH=$PWD/gguf-py:$PWD/scripts/calibration python3 -m pytest -q scripts/calibration/test_ml8_3_pack.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "gguf-py"))

import gguf  # noqa: E402
from gguf import GGMLQuantizationType  # noqa: E402
from gguf.constants import GGML_QUANT_SIZES  # noqa: E402

from ml8_to_gguf import (  # noqa: E402
    convert_to_ml8_gguf,
    pack_ml8_3_blocks,
    unpack_ml8_3_blocks,
    ML8_3_BLOCK_BYTES,
)
from centroid_quantizer import (  # noqa: E402
    CentroidQuantizer,
    resolve_bits_centroids,
    bits_from_n_centroids,
    snap_to_e4m3,
)

# Golden vector (shared with the C side): scale 2.0, idx(e) = (e*5 + (e>>3)*3 + 1) % 8.
GOLDEN_HEX = ("00000040"
              "3939e4e493934e4e3939e4e493934e4e"
              "d2a54b962d5ab469")


def _golden_indices() -> np.ndarray:
    e = np.arange(64)
    return ((e * 5 + (e >> 3) * 3 + 1) % 8).astype(np.uint8)


def test_ml8_3_type_and_quant_size():
    assert GGMLQuantizationType.ML8_3.value == 59
    assert GGML_QUANT_SIZES[GGMLQuantizationType.ML8_3] == (64, 28)
    assert ML8_3_BLOCK_BYTES == 28


def test_golden_bytes():
    idx = _golden_indices()[None, :]                   # [1, 64]
    scales = np.array([[2.0]], dtype=np.float32)       # [1, 1]
    packed = pack_ml8_3_blocks(idx, scales)
    assert packed.shape == (1, 28)
    assert packed.dtype == np.uint8
    assert packed.tobytes().hex() == GOLDEN_HEX


def test_golden_unpack_inverse():
    raw = np.frombuffer(bytes.fromhex(GOLDEN_HEX), dtype=np.uint8).reshape(1, 28)
    idx, scales = unpack_ml8_3_blocks(raw)
    assert np.array_equal(idx[0], _golden_indices())
    assert scales.shape == (1, 1) and float(scales[0, 0]) == 2.0


def test_pack_unpack_round_trip_random():
    rng = np.random.default_rng(1234)
    N, K = 48, 320
    idx = rng.integers(0, 8, size=(N, K), dtype=np.uint8)
    scales = rng.uniform(1e-3, 4.0, size=(N, K // 64)).astype(np.float32)
    packed = pack_ml8_3_blocks(idx, scales)
    # Size: N*K/64*28 bytes.
    assert packed.size == N * K // 64 * 28 == 6720
    assert packed.shape == (N, (K // 64) * 28)
    got_idx, got_scales = unpack_ml8_3_blocks(packed)
    assert got_idx.shape == (N, K) and got_idx.dtype == np.uint8
    assert np.array_equal(got_idx, idx)
    assert np.array_equal(got_scales, scales)


def test_pack_accepts_torch_and_rejects_bad_input():
    idx = torch.randint(0, 8, (4, 128), dtype=torch.int8)
    scales = torch.rand(4, 2)
    a = pack_ml8_3_blocks(idx, scales)
    b = pack_ml8_3_blocks(idx.numpy(), scales.numpy())
    assert np.array_equal(a, b)
    with pytest.raises(ValueError):
        pack_ml8_3_blocks(torch.full((2, 64), 8, dtype=torch.int8), torch.ones(2, 1))
    with pytest.raises(ValueError):
        pack_ml8_3_blocks(torch.zeros(2, 60, dtype=torch.int8), torch.ones(2, 1))
    with pytest.raises(ValueError):
        pack_ml8_3_blocks(torch.zeros(2, 64, dtype=torch.int8), torch.ones(2, 2))


def test_bits_resolution_and_metadata():
    assert resolve_bits_centroids(None, None) == (4, 16)     # default unchanged
    assert resolve_bits_centroids(3, None) == (3, 8)
    assert resolve_bits_centroids(4, 16) == (4, 16)
    with pytest.raises(ValueError):
        resolve_bits_centroids(3, 16)
    with pytest.raises(ValueError):
        resolve_bits_centroids(2, None)
    assert bits_from_n_centroids(8) == 3 and bits_from_n_centroids(16) == 4


def test_e4m3_snap_with_8_centroids():
    """--snap-centroids e4m3 path with an 8-level codebook: every fitted centroid lands
    on the e4m3 lattice, and indices stay in 0..7."""
    torch.manual_seed(0)
    x = torch.randn(16, 64)
    q = CentroidQuantizer(n_centroids=8, n_iter=10)
    q.configure(bits=3, sym=True, snap_centroids="e4m3")
    assert q.maxq.item() == 7
    q.find_params(x, weight=True)
    assert torch.equal(snap_to_e4m3(q.centroids), q.centroids)
    out = q.quantize(x[:, :1])
    assert out.shape == (16, 1)
    assert int(q.last_indices.max()) <= 7 and int(q.last_indices.min()) >= 0


def test_configure_rejects_bits_mismatch():
    q = CentroidQuantizer(n_centroids=8)
    with pytest.raises(AssertionError):
        q.configure(bits=4)


# ── End-to-end converter ──────────────────────────────────────────────────

def _write_base_gguf(path: Path, N: int, K: int, extra_moe: bool = False) -> np.ndarray:
    w = np.random.default_rng(7).standard_normal((N, K)).astype(np.float16)
    wr = gguf.GGUFWriter(str(path), arch="llama")
    wr.add_block_count(1)
    wr.add_tensor("blk.0.ffn_gate.weight", w)
    if extra_moe:
        m = np.random.default_rng(8).standard_normal((2, N, K)).astype(np.float16)
        wr.add_tensor("blk.0.ffn_gate_exps.weight", m)
    wr.write_header_to_file()
    wr.write_kv_data_to_file()
    wr.write_tensors_to_file()
    wr.close()
    return w


def _make_blob(name: str, N: int, K: int, n_centroids: int, seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    G = K // 64
    cent = torch.sort(torch.rand(G, n_centroids, generator=g) * 2 - 1, dim=1).values
    return {
        "name": name,
        "shape": [N, K],
        "group_size": 64,
        "n_centroids": n_centroids,
        "bits": n_centroids.bit_length() - 1,
        "indices": torch.randint(0, n_centroids, (N, K), generator=g, dtype=torch.int8),
        "centroids_per_group": cent.float(),
        "scale_per_group": (torch.rand(N, G, generator=g) * 0.5 + 0.05).float(),
        "mse": 0.0, "w_snr_db": 0.0, "y_snr_db": 0.0, "rel_err": 0.0,
    }


def _convert(tmp_path: Path, blob: dict, *, bits=None, tag="x"):
    N, K = blob["shape"]
    calib = tmp_path / f"calib_{tag}"
    calib.mkdir()
    torch.save(blob, calib / "model_layers_0_mlp_gate_proj.pt")
    base = tmp_path / f"base_{tag}.gguf"
    _write_base_gguf(base, N, K)
    out = tmp_path / f"out_{tag}.gguf"
    convert_to_ml8_gguf(base, calib, out, min_coverage=0.0, bits=bits)
    return out


@pytest.mark.parametrize("n_centroids", [8, 16])
def test_converter_dense_writes_ml8_3_or_ml8_4(tmp_path, n_centroids):
    N, K = 48, 128                                    # 2 K-groups of 64
    G = K // 64
    blob = _make_blob("model.layers.0.mlp.gate_proj", N, K, n_centroids, seed=3)
    out = _convert(tmp_path, blob, tag=f"nc{n_centroids}")

    reader = gguf.GGUFReader(str(out))
    tmap = {t.name: t for t in reader.tensors}
    w = tmap["blk.0.ffn_gate.weight"]
    cent = tmap["blk.0.ffn_gate.centroids"]

    if n_centroids == 8:
        assert w.tensor_type == GGMLQuantizationType.ML8_3
        assert w.n_bytes == N * K // 64 * 28
        # Sidecar: numpy [n_groups_k, 8]; ggml ne0 = 8 (reader reports ggml order).
        assert tuple(cent.shape) == (8, G)
    else:
        assert w.tensor_type == GGMLQuantizationType.ML8_4
        assert w.n_bytes == N * (K // 64) * 36
        assert tuple(cent.shape) == (16, G)
    assert cent.tensor_type == GGMLQuantizationType.F8_E4M3
    assert cent.n_bytes == G * n_centroids


def test_converter_ml8_3_reconstructs_within_e4m3_rounding(tmp_path):
    N, K = 48, 128
    G = K // 64
    blob = _make_blob("model.layers.0.mlp.gate_proj", N, K, 8, seed=5)
    out = _convert(tmp_path, blob, tag="recon")

    reader = gguf.GGUFReader(str(out))
    tmap = {t.name: t for t in reader.tensors}
    assert tmap["blk.0.ffn_gate.weight"].tensor_type == GGMLQuantizationType.ML8_3
    raw = np.asarray(tmap["blk.0.ffn_gate.weight"].data).reshape(N, G * 28)
    idx, scales = unpack_ml8_3_blocks(raw)
    assert np.array_equal(idx, blob["indices"].numpy().astype(np.uint8))
    assert np.array_equal(scales, blob["scale_per_group"].numpy())

    # Sidecar bytes are e4m3 of the fp32 centroids; LUT reconstruction of w.
    cent_bytes = np.asarray(tmap["blk.0.ffn_gate.centroids"].data).reshape(G, 8).astype(np.uint8)
    cent_e4m3 = torch.from_numpy(cent_bytes).view(torch.float8_e4m3fn).float().numpy()
    cent_fp32 = blob["centroids_per_group"].numpy()
    assert np.array_equal(cent_e4m3, torch.from_numpy(cent_fp32).to(torch.float8_e4m3fn).float().numpy())

    group = np.repeat(np.arange(G), 64)                              # [K]
    w_rec = cent_e4m3[group[None, :], idx] * scales[:, group]        # [N, K]
    c_orig = cent_fp32[group[None, :], idx]
    w_orig = c_orig * scales[:, group]
    # e4m3 has 3 mantissa bits: relative rounding <= 2^-4, subnormal floor 2^-9.
    bound = np.abs(scales[:, group]) * (np.abs(c_orig) * 2.0 ** -3 + 2.0 ** -9) + 1e-6
    assert np.all(np.abs(w_rec - w_orig) <= bound), "LUT reconstruction outside e4m3 rounding bound"


def test_converter_rejects_3bit_moe(tmp_path):
    N, K = 16, 64
    calib = tmp_path / "calib_moe"
    calib.mkdir()
    for e in range(2):
        blob = _make_blob(f"model.layers.0.mlp.experts.{e}.gate_proj", N, K, 8, seed=10 + e)
        torch.save(blob, calib / f"model_layers_0_mlp_experts_{e}_gate_proj.pt")
    base = tmp_path / "base_moe.gguf"
    _write_base_gguf(base, N, K, extra_moe=True)
    with pytest.raises(ValueError, match="dense-only"):
        convert_to_ml8_gguf(base, calib, tmp_path / "moe.gguf", min_coverage=0.0)


def test_converter_bits_override_mismatch_rejected(tmp_path):
    blob = _make_blob("model.layers.0.mlp.gate_proj", 16, 64, 8, seed=21)
    with pytest.raises(ValueError, match="--bits 4"):
        _convert(tmp_path, blob, bits=4, tag="mismatch")


if __name__ == "__main__":
    import pytest as _pt
    sys.exit(_pt.main([__file__, "-q"]))
