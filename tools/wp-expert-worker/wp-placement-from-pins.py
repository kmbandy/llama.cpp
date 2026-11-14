#!/usr/bin/env python3
"""Generate an expert placement file from a WP_EXPERT_PIN_FILE-style pins file.

Input pins file: one pair per line, `layer expert # heat`, hottest first
(the same format dump_access_counts() writes and the worker's pin loader reads).

Output placement file (`layer expert owner`, see
src/weight-pager/wp-placement.h): the top N pairs are assigned to OWNER_A. The
rest are left unassigned, which is the job of the worker started with
--placement-default (OWNER_B).

Usage:
  wp-placement-from-pins.py --pins PINS --out PLACEMENT (--top-n N | --budget-bytes B)
      [--page-bytes 2768896] [--owner-a A] [--owner-b B]

--budget-bytes B selects N = floor(B / page-bytes). The worker's STATIC fit check
is the authority on whether the pages fit (per size class, after slot pads);
this script only sizes N from the single page size it is given.
"""

import argparse
import sys

DEFAULT_PAGE_BYTES = 2768896  # bytes per expert page (one (layer, expert) shard group)


def read_pins(path):
    pairs = []
    seen = set()
    with open(path, "r", encoding="utf-8") as handle:
        for number, raw in enumerate(handle, start=1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            fields = line.split()
            if len(fields) < 2:
                sys.exit(f"{path}:{number}: expected 'layer expert [# heat]'")
            try:
                layer = int(fields[0])
                expert = int(fields[1])
            except ValueError:
                sys.exit(f"{path}:{number}: layer and expert must be integers")
            if layer < 0 or expert < 0:
                sys.exit(f"{path}:{number}: layer and expert must be non-negative")
            key = (layer, expert)
            if key in seen:
                continue  # keep the hottest (first) occurrence
            seen.add(key)
            pairs.append(key)
    if not pairs:
        sys.exit(f"{path}: no pairs")
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pins", required=True, help="pins file, hottest first")
    parser.add_argument("--out", required=True, help="placement file to write")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--top-n", type=int, help="number of hottest pairs for owner A")
    group.add_argument("--budget-bytes", type=int, help="VRAM byte budget for owner A")
    parser.add_argument("--page-bytes", type=int, default=DEFAULT_PAGE_BYTES)
    parser.add_argument("--owner-a", default="A", help="label for the hot set (default A)")
    parser.add_argument("--owner-b", default="B", help="label of the default owner (default B)")
    args = parser.parse_args()

    pairs = read_pins(args.pins)
    if args.top_n is not None:
        n = args.top_n
    else:
        if args.page_bytes <= 0:
            sys.exit("--page-bytes must be positive")
        n = args.budget_bytes // args.page_bytes
    if n <= 0:
        sys.exit("owner A would get no pairs; the placement file would have no assignments")
    if n > len(pairs):
        sys.exit(f"asked for {n} pairs but the pins file has {len(pairs)}")
    if args.owner_a == args.owner_b or not args.owner_a or not args.owner_b:
        sys.exit("--owner-a and --owner-b must be distinct, non-empty labels")
    for label in (args.owner_a, args.owner_b):
        if any(ch.isspace() or ch == "#" for ch in label):
            sys.exit(f"owner label '{label}' must not contain whitespace or '#'")

    with open(args.out, "w", encoding="utf-8") as out:
        out.write(f"# generated from {args.pins}\n")
        out.write(f"# owner {args.owner_a}: top {n} pairs, "
                  f"{n * args.page_bytes} bytes at {args.page_bytes} bytes/page\n")
        out.write(f"# default owner {args.owner_b}: every other pair "
                  f"(start that worker with --placement-default)\n")
        for layer, expert in pairs[:n]:
            out.write(f"{layer} {expert} {args.owner_a}\n")

    print(f"wrote {n} {args.owner_a} pairs to {args.out}; "
          f"{len(pairs) - n} pairs left to default owner {args.owner_b}", file=sys.stderr)


if __name__ == "__main__":
    main()
