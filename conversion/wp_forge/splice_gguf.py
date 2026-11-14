#!/usr/bin/env python3
"""Splice a forge patch GGUF into an existing GGUF.

  splice_gguf.py ORIG PATCH OUT [--drop REGEX ...] [--min-free-extra-gb 10] [--force]

OUT gets ORIG's KV metadata and tensor order. A tensor whose name is in PATCH
is written from PATCH (type, shape, bytes); every other tensor is copied
byte-for-byte from ORIG. Tensors that PATCH has and ORIG does not (e.g. new
ml8 sidecars) are appended after ORIG's tensors in PATCH's order.

--drop REGEX (repeatable, re.search on the name) removes ORIG tensors that
match, e.g. the stale centroids/rotation sidecars of a replaced ml8_4 tensor.
Drops never touch PATCH: a PATCH tensor is always written, even if its name
matches a drop regex.

Bytes are streamed from the mmapped inputs in chunks: nothing is loaded whole.
Before writing, the free space on OUT's filesystem must cover the output size
plus --min-free-extra-gb (default 10); otherwise the script exits without
writing anything. Extra tensors in PATCH that ORIG lacks and whose shapes or
types disagree with an ORIG tensor of the same name are an error.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "gguf-py"))
import gguf  # noqa: E402
from gguf import GGUFReader, GGUFWriter, GGUFValueType  # noqa: E402

CHUNK = 256 << 20


def plan(orig: GGUFReader, patch: GGUFReader, drop: tuple[re.Pattern, ...] = ()):
    """[(name, source_tensor, origin)] in output order; origin: orig|patch|new.
    drop: compiled regexes; ORIG tensors whose name matches one are omitted."""
    pmap = {t.name: t for t in patch.tensors}
    kept = set()
    out = []
    for t in orig.tensors:
        if any(r.search(t.name) for r in drop):
            continue
        kept.add(t.name)
        if t.name in pmap:
            p = pmap[t.name]
            if tuple(p.shape) != tuple(t.shape):
                raise SystemExit(f"{t.name}: shape {tuple(t.shape)} in ORIG vs {tuple(p.shape)} in PATCH")
            out.append((t.name, p, "patch"))
        else:
            out.append((t.name, t, "orig"))
    for p in patch.tensors:
        if p.name not in kept:
            out.append((p.name, p, "new"))
    return out


def copy_kv(reader: GGUFReader, writer: GGUFWriter) -> None:
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), val_type, sub_type=sub_type)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("orig", type=Path)
    ap.add_argument("patch", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--drop", action="append", default=[], metavar="REGEX",
                    help="omit ORIG tensors whose name matches REGEX (re.search); repeatable")
    ap.add_argument("--min-free-extra-gb", type=float, default=10.0)
    ap.add_argument("--force", action="store_true", help="overwrite OUT if it exists")
    ap.add_argument("--dry-run", action="store_true", help="print the splice plan and size, write nothing")
    args = ap.parse_args()

    try:
        drop = tuple(re.compile(r) for r in args.drop)
    except re.error as e:
        raise SystemExit(f"--drop: bad regex: {e}")
    orig = GGUFReader(args.orig)
    patch = GGUFReader(args.patch)
    items = plan(orig, patch, drop)

    alignment = getattr(orig, "alignment", 32)
    # bytes the output will hold, to check disk space before any write
    def pad(n: int) -> int:
        return ((n + alignment - 1) // alignment) * alignment
    body = sum(pad(src.n_bytes) for _, src, _ in items)
    counts = {k: sum(1 for _, _, o in items if o == k) for k in ("orig", "patch", "new")}
    print(f"ORIG {args.orig}: {len(orig.tensors)} tensors; PATCH {args.patch}: {len(patch.tensors)} tensors")
    print(f"OUT tensors: {len(items)} = {counts['orig']} orig + {counts['patch']} from patch + {counts['new']} new")
    print(f"OUT data bytes ~{body / 1e9:.2f} GB")
    if args.dry_run:
        return 0

    if args.out.exists() and not args.force:
        raise SystemExit(f"{args.out} exists (use --force)")
    free = shutil.disk_usage(args.out.parent).free
    need = body + int(args.min_free_extra_gb * 1e9)
    if free < need:
        raise SystemExit(f"not enough space on {args.out.parent}: free {free / 1e9:.1f} GB, "
                         f"need {need / 1e9:.1f} GB (output {body / 1e9:.1f} GB + {args.min_free_extra_gb} GB)")

    arch = orig.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    writer = GGUFWriter(args.out, arch=arch)
    writer.data_alignment = alignment
    copy_kv(orig, writer)
    for name, src, _ in items:
        writer.add_tensor_info(name, src.data.shape, src.data.dtype, src.data.nbytes, src.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    fout = writer.fout[0]
    writer.write_padding(fout, fout.tell())
    done = 0
    for i, (name, src, origin) in enumerate(items):
        flat = src.data.reshape(-1).view("uint8")
        n = flat.nbytes
        for s in range(0, n, CHUNK):
            fout.write(memoryview(flat[s:s + CHUNK]))
        writer.write_padding(fout, fout.tell())
        done += n
        if i % 100 == 0 or i == len(items) - 1:
            print(f"[{i + 1}/{len(items)}] {origin:6s} {name} {src.tensor_type.name} {done / 1e9:.2f} GB", flush=True)
    writer.close()
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 1e9:.2f} GB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
