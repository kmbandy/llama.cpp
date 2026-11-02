# scripts/calibration/tests/test_e4m3_codecs.py
#
# Exhaustive check of the Python OCP e4m3fn (fp8 E4M3) decoders and encoders against an exact
# reference (no torch in the reference itself):
#   e == 0          : (-1)^s * m * 2^-9                 (subnormal)
#   e == 15, m == 7 : NaN (no infinities)
#   otherwise       : (-1)^s * (1 + m/8) * 2^(e-7)
# Encoders: round-to-nearest-even, saturate at +-448, NaN/Inf -> S.1111.111.
#
# Covers: ml8_e4m3_sim (decode + scalar and vectorized encode), fit_centroids_from_dump,
# export_centroids, fit_centroids, and the independent numpy decoder in test_convert_fp8_rotated.
# torch.float8_e4m3fn is used only as a cross-check; the reference above is the oracle.

import math
import sys
from pathlib import Path

import numpy as np
import pytest

CALIB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CALIB))
sys.path.insert(0, str(CALIB / "tests"))

import ml8_e4m3_sim as sim                         # noqa: E402
import fit_centroids_from_dump as dump_fit         # noqa: E402
import export_centroids as exp_c                   # noqa: E402
import fit_centroids as fit_c                      # noqa: E402
from test_convert_fp8_rotated import _decode_e4m3_bytes_numpy  # noqa: E402

torch = pytest.importorskip("torch")


def ref_decode(code: int) -> float:
    s = (code >> 7) & 1
    e = (code >> 3) & 0xF
    m = code & 0x7
    if e == 15 and m == 7:
        return math.nan
    v = m * 2.0 ** -9 if e == 0 else (1.0 + m / 8.0) * 2.0 ** (e - 7)
    return -v if s else v


FINITE_CODES = [c for c in range(256) if not ((c & 0x7F) == 0x7F)]
POS_CODES = list(range(0, 0x7F))  # 0x00..0x7E: finite non-negative codes, monotone in value


def ref_encode(x: float) -> int:
    """Exact RNE: nearest finite magnitude, ties to even code, saturate at 448."""
    if math.isnan(x) or math.isinf(x):
        return (0x80 if math.copysign(1.0, x) < 0 else 0) | 0x7F
    sign = 0x80 if math.copysign(1.0, x) < 0 else 0
    a = abs(x)
    if a >= 448.0:
        return sign | 0x7E
    best, best_d = 0, a
    for c in POS_CODES[1:]:
        d = abs(a - ref_decode(c))
        if d < best_d or (d == best_d and (c & 1) == 0):
            best, best_d = c, d
    return sign | best


def same(got: float, want: float) -> bool:
    if math.isnan(want):
        return math.isnan(got)
    return got == want and math.copysign(1.0, got) == math.copysign(1.0, want)


# ---------------------------------------------------------------- decoders


def test_torch_reference_agrees_with_exact_reference():
    # Sanity on the oracle itself: torch's float8_e4m3fn must match the exact reference on all bytes.
    raw = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.float64).numpy()
    for c in range(256):
        assert same(float(raw[c]), ref_decode(c)), f"torch disagrees at 0x{c:02x}"


def test_ml8_e4m3_sim_decode_all_bytes():
    bad = [c for c in range(256) if not same(sim.e4m3_bits_to_fp32(c), ref_decode(c))]
    assert not bad, [f"0x{c:02x}" for c in bad]


def test_fit_centroids_from_dump_decode_all_bytes():
    bad = [c for c in range(256) if not same(dump_fit.e4m3_byte_to_float(c), ref_decode(c))]
    assert not bad, [f"0x{c:02x}" for c in bad]


def test_fit_centroids_from_dump_magnitude_table():
    mags, codes = dump_fit.build_e4m3_magnitude_table()
    assert len(mags) == len(codes) == 127  # bytes 0..127 minus the NaN slot 0x7F
    assert all(np.diff(mags) > 0)
    for m, c in zip(mags, codes):
        assert m == ref_decode(int(c)), f"magnitude table byte 0x{int(c):02x}"


def test_export_centroids_enumeration_and_lookup():
    pairs = exp_c.enumerate_e4m3_positive_with_bytes()
    assert len(pairs) == 127
    for byte, val in pairs:
        assert val == ref_decode(byte), f"enumeration byte 0x{byte:02x}"
    for byte, val in pairs:
        assert exp_c.value_to_e4m3_byte(val, pairs) == byte


def test_fit_centroids_enumeration_is_exact_finite_set():
    got = fit_c.enumerate_e4m3_finite()
    want = sorted({ref_decode(c) for c in FINITE_CODES})
    assert len(got) == len(want) == 253  # 254 finite codes, +0 and -0 collapse
    assert np.array_equal(got, np.array(want, dtype=np.float64))


def test_convert_fp8_rotated_numpy_decoder_all_bytes():
    got = _decode_e4m3_bytes_numpy(np.arange(256, dtype=np.uint8))
    bad = [c for c in range(256) if not same(float(got[c]), ref_decode(c))]
    assert not bad, [f"0x{c:02x}" for c in bad]


# ---------------------------------------------------------------- encoders


def test_scalar_encode_roundtrip_all_finite_codes():
    bad = []
    for c in FINITE_CODES:
        v = sim.e4m3_bits_to_fp32(c)
        if sim.fp32_to_e4m3_bits(v) != c:
            bad.append(c)
    assert not bad, [f"0x{c:02x}" for c in bad]


def test_scalar_encode_midpoints_ties_to_even():
    bad = []
    for c in range(0, 0x7D + 1):
        lo, hi = ref_decode(c), ref_decode(c + 1)
        mid = 0.5 * (lo + hi)  # exact in fp32
        tie = c if (c & 1) == 0 else c + 1
        cases = [
            (mid, tie),
            (-mid, tie | 0x80),
            (np.nextafter(np.float32(mid), np.float32(0.0)), c),
            (np.nextafter(np.float32(mid), np.float32(1e30)), c + 1),
        ]
        for x, want in cases:
            got = sim.fp32_to_e4m3_bits(float(x))
            if got != want:
                bad.append((float(x), hex(got), hex(want)))
    assert not bad, bad[:10]


def test_scalar_encode_special_values():
    # list of pairs: 0.0 and -0.0 are equal as dict keys, so a dict would drop one of them
    cases = [
        (0.0, 0x00), (-0.0, 0x80), (448.0, 0x7E), (-448.0, 0xFE), (460.0, 0x7E), (1e9, 0x7E),
        (float("inf"), 0x7F), (float("-inf"), 0xFF), (float("nan"), 0x7F),
        (2.0 ** -10, 0x00), (-(2.0 ** -10), 0x80), (2.0 ** -6, 0x08), (1.0, 0x38),
    ]
    for x, want in cases:
        got = sim.fp32_to_e4m3_bits(x)
        assert got == want, f"x={x} got=0x{got:02x} want=0x{want:02x}"


def test_scalar_encode_random_vs_exact_reference():
    rng = np.random.default_rng(1234)
    xs = np.exp2(rng.uniform(-14.0, 10.0, 20000)) * rng.choice([-1.0, 1.0], 20000)
    bad = []
    for x in xs.astype(np.float32):
        if sim.fp32_to_e4m3_bits(float(x)) != ref_encode(float(x)):
            bad.append(float(x))
    assert not bad, bad[:10]


def test_vectorized_roundtrip_matches_scalar_and_reference():
    rng = np.random.default_rng(99)
    xs = (np.exp2(rng.uniform(-14.0, 10.0, 4096)) * rng.choice([-1.0, 1.0], 4096)).astype(np.float32)
    # Include every representable value and every midpoint so the vector path sees the boundaries.
    extra = []
    for c in range(0, 0x7D + 1):
        lo, hi = ref_decode(c), ref_decode(c + 1)
        extra += [0.5 * (lo + hi), -0.5 * (lo + hi)]
    xs = np.concatenate([xs, np.array(extra, dtype=np.float32)])
    out = sim.e4m3_roundtrip(torch.from_numpy(xs)).numpy()
    for x, y in zip(xs, out):
        want = ref_decode(ref_encode(float(x)))
        assert same(float(y), want), f"x={x}: vector roundtrip {y} want {want}"
