#!/usr/bin/env python3
"""dflash2_ml84_sidecar -- data-free ML8_4 conversion of the Inkling DFlash2
drafter's BF16 matrices WITHOUT rotation (identity), written as a binary
sidecar file consumed by the HIP drafter.

Reuses convert_fp8_rotated's ml8_4 pipeline (_process_rotate_ml8_4_chunked:
per-K-group 16-centroid e4m3 LUT fit on a uniform row subsample, then chunked
per-(row,group) absmax assign + block_ml8_4 pack) with an identity rotation
object whose forward(w) returns w. Nothing is rotated, so no rotation seed or
sidecar matrix is needed at inference time.

Source: GGUF with BF16 tensors. ggml shape is (K, N) = (ne[0], ne[1]); rows are
N, each of K contiguous columns (see convert_fp8_rotated.build_plan / _process_*).

Output layout (little-endian):
    b"DF2ML84\\0"            magic (8 bytes)
    u32 version = 1
    u32 n_tensors
    per tensor:
        u32 name_len, name bytes (utf-8)
        u32 N (rows), u32 K (cols), u32 n_groups (= K / 64)
        centroids: n_groups * 16 bytes   (F8_E4M3, cast_centroids_to_fp8)
        blocks:    N * n_groups * 36 bytes (block_ml8_4 = fp32 scale + 32
                   nibble bytes, lo-nibble first; row-major by row then group)

Tensors (skipped with a message when missing, non-BF16, or K % 64 != 0):
    blk.L.{attn_q,attn_k,attn_v,attn_output,ffn_gate,ffn_up,ffn_down,
           attn_conv_proj,ffn_conv_proj}.weight   for L in 0..4
    fc.weight, output.weight

Usage:
    python3 dflash2_ml84_sidecar.py --dry-run
    python3 dflash2_ml84_sidecar.py --device cuda:0
"""
from __future__ import annotations

import argparse
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent.parent / "gguf-py"))

import gguf  # noqa: E402
from gguf import GGMLQuantizationType  # noqa: E402

import convert_fp8_rotated as cf  # noqa: E402

DEFAULT_SRC = Path("/home/kmbandy/models/dflash2-inkling/dflash2-inkling-bf16-head2.gguf")
DEFAULT_OUT = Path("/home/kmbandy/models/dflash2-inkling/dflash2-inkling-ml84.sidecar")

MAGIC = b"DF2ML84\0"
VERSION = 1
N_LAYERS = 5
BLOCK_ROLES = (
    "attn_q", "attn_k", "attn_v", "attn_output",
    "ffn_gate", "ffn_up", "ffn_down",
    "attn_conv_proj", "ffn_conv_proj",
)
QK = cf.QK_ML8                # 64
BLOCK_BYTES = cf.ML8_BLOCK_BYTES  # 36
N_CENTROIDS = cf.N_CENTROIDS  # 16
VERIFY_ROWS = 2048


class IdentityRotation:
    """Rotation stand-in for the ml8_4 pipeline: no rotation at all."""

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        return w


def target_names() -> list[str]:
    names = [f"blk.{L}.{role}.weight" for L in range(N_LAYERS) for role in BLOCK_ROLES]
    names += ["fc.weight", "output.weight"]
    return names


def select_tensors(reader: gguf.GGUFReader) -> list[tuple[str, int, int, object]]:
    """Return [(name, K, N, tensor)] for every target that exists, is BF16 and
    has K % 64 == 0. Prints a message for each skipped target."""
    by_name = {t.name: t for t in reader.tensors}
    selected = []
    for name in target_names():
        t = by_name.get(name)
        if t is None:
            print(f"[skip] {name}: not present in source")
            continue
        if t.tensor_type != GGMLQuantizationType.BF16:
            print(f"[skip] {name}: tensor_type {t.tensor_type.name} is not BF16")
            continue
        shape = tuple(int(s) for s in t.shape)  # ggml ne order: (K, N)
        if len(shape) != 2:
            print(f"[skip] {name}: expected 2D weight, got shape {shape}")
            continue
        K, N = shape
        if K % QK != 0:
            print(f"[skip] {name}: K={K} not divisible by {QK}")
            continue
        selected.append((name, K, N, t))
    return selected


def entry_bytes(name: str, K: int, N: int) -> int:
    n_groups = K // QK
    return 4 + len(name.encode("utf-8")) + 12 + n_groups * N_CENTROIDS + N * n_groups * BLOCK_BYTES


def verify_tensor(t, K: int, N: int, packed: np.ndarray, cbytes: np.ndarray,
                  device: torch.device) -> float:
    """relL2 of dequantized (centroids[idx] * scale), decoded from the packed
    block bytes exactly as the HIP drafter reads them, vs the original fp32
    weight, over a uniform subsample of up to VERIFY_ROWS rows."""
    n_groups = K // QK
    n_sample = min(VERIFY_ROWS, N)
    sample = np.unique(np.linspace(0, N - 1, num=n_sample, dtype=np.int64))
    S = len(sample)

    blk = packed[sample].reshape(S, n_groups, BLOCK_BYTES)
    scale = np.ascontiguousarray(blk[:, :, 0:4]).view("<f4").reshape(S, n_groups)
    qs = blk[:, :, 4:]                                  # [S, G, 32]
    idx = np.empty((S, n_groups, QK), dtype=np.uint8)
    idx[:, :, 0::2] = qs & 0x0F                         # lo nibble = even K position
    idx[:, :, 1::2] = qs >> 4                           # hi nibble = odd K position

    cents = torch.from_numpy(np.ascontiguousarray(cbytes)).view(torch.float8_e4m3fn)
    cents = cents.to(torch.float32).numpy()             # [G, 16]
    g_idx = np.arange(n_groups)[None, :, None]
    deq = cents[g_idx, idx] * scale[:, :, None]         # [S, G, 64]
    deq_t = torch.from_numpy(deq.reshape(S, K).astype(np.float32)).to(device)

    ref = cf._bf16_rows_to_fp32_gpu_indices(t, device, sample)  # [S, K]
    num = torch.linalg.vector_norm(deq_t - ref).item()
    den = torch.linalg.vector_norm(ref).item()
    return num / den if den > 0 else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC,
                    help="BF16 DFlash2 drafter GGUF")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT,
                    help="output sidecar path")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--fit-rows", type=int, default=cf._ML8_FIT_ROWS_DEFAULT,
                    help="rows subsampled for the centroid LUT fit per tensor "
                         f"(default {cf._ML8_FIT_ROWS_DEFAULT}, as convert_fp8_rotated)")
    ap.add_argument("--chunk-rows", type=int, default=cf._CHUNK_ROWS,
                    help=f"GPU row-chunk size (default {cf._CHUNK_ROWS})")
    ap.add_argument("--fit-group-chunk", type=int, default=cf._ML8_FIT_GROUP_CHUNK_DEFAULT,
                    help="K-groups fit per batched Lloyd-Max call "
                         f"(default {cf._ML8_FIT_GROUP_CHUNK_DEFAULT})")
    ap.add_argument("--dry-run", action="store_true",
                    help="list tensors and shapes only; write nothing")
    args = ap.parse_args()

    reader = gguf.GGUFReader(args.src)
    print(f"[base] {args.src}  tensors={len(reader.tensors)}")
    selected = select_tensors(reader)

    print(f"\n{len(selected)} tensor(s) to convert:")
    total_est = 0
    for name, K, N, _t in selected:
        nb = entry_bytes(name, K, N)
        total_est += nb
        print(f"  {name:32s} K={K:<6d} N={N:<7d} n_groups={K // QK:<4d} bytes={nb}")
    print(f"estimated sidecar size: {total_est} bytes (+ {len(MAGIC) + 8} header)")

    if args.dry_run:
        return 0
    if not selected:
        print("nothing to convert; not writing output")
        return 1

    device = torch.device(args.device)
    rot = IdentityRotation()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    with open(args.out, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<II", VERSION, len(selected)))
        for name, K, N, t in selected:
            t0 = time.time()
            e = {"name": name, "shape": (K, N)}
            packed, cbytes = cf._process_rotate_ml8_4_chunked(
                t, e, device, rot,
                chunk_rows=args.chunk_rows, fit_rows=args.fit_rows,
                row_offset=0, batched_fit=True,
                fit_group_chunk=args.fit_group_chunk,
            )
            n_groups = K // QK
            assert packed.shape == (N, n_groups * BLOCK_BYTES), packed.shape
            assert cbytes.shape == (n_groups, N_CENTROIDS), cbytes.shape

            name_b = name.encode("utf-8")
            f.write(struct.pack("<I", len(name_b)))
            f.write(name_b)
            f.write(struct.pack("<III", N, K, n_groups))
            f.write(np.ascontiguousarray(cbytes, dtype=np.uint8).tobytes())
            f.write(np.ascontiguousarray(packed, dtype=np.uint8).tobytes())

            rel = verify_tensor(t, K, N, packed, cbytes, device)
            print(f"  {name:32s} N={N} K={K} relL2={rel:.5f} "
                  f"({time.time() - t0:.1f}s)")
            del packed, cbytes
            if device.type == "cuda":
                torch.cuda.empty_cache()

        total = f.tell()

    print(f"\nwrote {args.out}: {total} bytes ({total / 2**20:.1f} MiB), "
          f"{len(selected)} tensors, {time.time() - t_all:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
