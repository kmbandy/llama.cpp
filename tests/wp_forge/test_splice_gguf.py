"""CPU-only checks for conversion/wp_forge/splice_gguf.py on tiny synthetic GGUFs."""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gguf-py"))

import gguf  # noqa: E402
from gguf import GGUFReader  # noqa: E402

# load by path: the wp_forge package __init__ chain pulls in the converter (transformers)
_spec = importlib.util.spec_from_file_location("splice_gguf", ROOT / "conversion" / "wp_forge" / "splice_gguf.py")
sg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sg)

DROP = r"^(blk\.\d+\.(attn_q|attn_k|attn_v|attn_qkv|attn_gate|attn_output|ssm_out)|output)\.(centroids|rotation_h_a|rotation_meta)$"


def write_gguf(path: Path, tensors: dict[str, np.ndarray], dtype_of: dict[str, type] | None = None) -> Path:
    w = gguf.GGUFWriter(str(path), arch="llama")
    w.add_string("general.name", "tiny")
    w.add_uint32("llama.block_count", 4)
    w.add_array("qwen4exp.attention.compress_ratios", [0, 4, 0, 4])
    w.add_bool("weight_pager.routed_experts_external", True)
    for name, arr in tensors.items():
        w.add_tensor(name, arr.astype(dtype_of[name]) if dtype_of and name in dtype_of else arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def read_gguf(path: Path):
    r = GGUFReader(str(path))
    tensors = {t.name: (t.tensor_type, tuple(int(x) for x in t.shape), t.data.tobytes()) for t in r.tensors}
    kv = {k: f.contents() for k, f in r.fields.items() if not k.startswith("GGUF.")}
    return tensors, kv


def make_orig(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    t = {
        "blk.0.attn_q.weight": rng.standard_normal((4, 8)),
        "blk.0.attn_q.centroids": rng.standard_normal((2, 16)),
        "blk.0.attn_q.rotation_h_a": rng.standard_normal((4, 4)),
        "blk.0.attn_q.rotation_meta": rng.standard_normal((4,)),
        "blk.0.ffn_up.weight": rng.standard_normal((4, 8)),
        "blk.0.ffn_up.centroids": rng.standard_normal((2, 16)),
        "output.weight": rng.standard_normal((4, 8)),
        "output.centroids": rng.standard_normal((2, 16)),
        "token_embd.weight": rng.standard_normal((8, 4)),
    }
    return write_gguf(tmp_path / "orig.gguf", {k: v.astype(np.float32) for k, v in t.items()})


def make_patch(tmp_path: Path) -> Path:
    rng = np.random.default_rng(1)
    t = {"blk.0.attn_q.weight": rng.standard_normal((4, 8)).astype(np.float16),
         "output.weight": rng.standard_normal((4, 8)).astype(np.float16)}
    return write_gguf(tmp_path / "patch.gguf", {k: v for k, v in t.items()})


def splice(tmp_path: Path, *extra: str) -> Path:
    out = tmp_path / "out.gguf"
    argv = ["splice_gguf.py", str(make_orig(tmp_path)), str(make_patch(tmp_path)), str(out),
            "--min-free-extra-gb", "0", *extra]
    old = sys.argv
    sys.argv = argv
    try:
        assert sg.main() == 0
    finally:
        sys.argv = old
    return out


def test_splice_replaces_tensor(tmp_path: Path) -> None:
    orig_t, _ = read_gguf(make_orig(tmp_path))
    patch_t, _ = read_gguf(make_patch(tmp_path))
    out = splice(tmp_path, "--drop", DROP)
    out_t, _ = read_gguf(out)
    assert out_t["blk.0.attn_q.weight"] == patch_t["blk.0.attn_q.weight"]
    assert out_t["blk.0.attn_q.weight"][0] == gguf.GGMLQuantizationType.F16
    assert out_t["blk.0.attn_q.weight"] != orig_t["blk.0.attn_q.weight"]


def test_drop_removes_sidecars_only(tmp_path: Path) -> None:
    out_t, _ = read_gguf(splice(tmp_path, "--drop", DROP))
    for gone in ("blk.0.attn_q.centroids", "blk.0.attn_q.rotation_h_a", "blk.0.attn_q.rotation_meta",
                 "output.centroids"):
        assert gone not in out_t, gone
    # sidecars of tensors the regex does not name stay
    assert "blk.0.ffn_up.centroids" in out_t


def test_untouched_tensors_byte_identical(tmp_path: Path) -> None:
    orig_t, _ = read_gguf(make_orig(tmp_path))
    out_t, _ = read_gguf(splice(tmp_path, "--drop", DROP))
    for name in ("blk.0.ffn_up.weight", "blk.0.ffn_up.centroids", "token_embd.weight"):
        assert out_t[name] == orig_t[name], name


def test_kv_preserved(tmp_path: Path) -> None:
    _, orig_kv = read_gguf(make_orig(tmp_path))
    _, out_kv = read_gguf(splice(tmp_path, "--drop", DROP))
    for key, val in orig_kv.items():
        assert out_kv[key] == val, key
    assert out_kv["qwen4exp.attention.compress_ratios"] == [0, 4, 0, 4]
    assert out_kv["weight_pager.routed_experts_external"] is True


def test_patch_tensor_survives_drop(tmp_path: Path) -> None:
    """a drop regex never removes a PATCH tensor, even one whose name matches it"""
    orig = write_gguf(tmp_path / "o.gguf", {"blk.0.attn_q.centroids": np.zeros((2, 4), np.float32),
                                            "blk.0.attn_q.weight": np.zeros((2, 4), np.float32)})
    patch = write_gguf(tmp_path / "p.gguf", {"blk.0.attn_q.centroids": np.ones((2, 4), np.float32)})
    out = tmp_path / "o2.gguf"
    old = sys.argv
    sys.argv = ["splice_gguf.py", str(orig), str(patch), str(out), "--min-free-extra-gb", "0", "--drop", DROP]
    try:
        assert sg.main() == 0
    finally:
        sys.argv = old
    out_t, _ = read_gguf(out)
    assert "blk.0.attn_q.centroids" in out_t
    assert np.all(np.frombuffer(out_t["blk.0.attn_q.centroids"][2], np.float32) == 1.0)


def test_bad_drop_regex_exits(tmp_path: Path) -> None:
    old = sys.argv
    sys.argv = ["splice_gguf.py", str(make_orig(tmp_path)), str(make_patch(tmp_path)),
                str(tmp_path / "x.gguf"), "--drop", "("]
    try:
        with pytest.raises(SystemExit, match="bad regex"):
            sg.main()
    finally:
        sys.argv = old


def test_plan_drop_unit() -> None:
    assert re.search(DROP, "blk.12.ssm_out.centroids")
    assert not re.search(DROP, "blk.12.ffn_down.centroids")
    assert not re.search(DROP, "output.weight")
