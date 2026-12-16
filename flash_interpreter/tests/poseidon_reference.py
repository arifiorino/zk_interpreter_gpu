"""Independent integer-arithmetic reference for Plonky2's original Poseidon.

The parameter table is pinned to Plonky2 commit
5d9da5a65bbcba2c66eb29c035090eb2e9ccb05f:
https://github.com/0xPolygonZero/plonky2/tree/5d9da5a65bbcba2c66eb29c035090eb2e9ccb05f

The four known answers are taken from its poseidon_goldilocks.rs tests.
Copyright (c) 2022-2025 The Plonky2 Authors, MIT license; the complete notice
is retained in native/poseidon_constants.h. No third-party package is needed.
"""

import hashlib
import json
from pathlib import Path
import re
import struct

P = 0xFFFFFFFF00000001
WIDTH = 12
FULL_ROUNDS = 8
PARTIAL_ROUNDS = 22
ROUNDS = FULL_ROUNDS + PARTIAL_ROUNDS
UPSTREAM_COMMIT = "5d9da5a65bbcba2c66eb29c035090eb2e9ccb05f"
PARAMETER_SHA256 = "ac05fdbd2036df38b9cacf6d438c03c22bca4403cc06f29ea26ce82a5bc444c3"
HEADER = Path(__file__).resolve().parents[1] / "native/poseidon_constants.h"


def _array(name):
    declaration = re.search(
        r"inline constexpr uint64_t " + name + r"\[[^;=]+?=\s*\{(.*?)\};", HEADER.read_text(), re.S
    )
    if declaration is None:
        raise ValueError(f"Missing Poseidon parameter array: {name}")
    return tuple(int(value, 0) for value in re.findall(
        r"0x[0-9a-fA-F]+|\b[0-9]+\b", declaration.group(1)
    ))


_ROUND_CONSTANTS_FLAT = _array("ROUND_CONSTANTS")
ROUND_CONSTANTS = tuple(
    _ROUND_CONSTANTS_FLAT[start:start + WIDTH]
    for start in range(0, len(_ROUND_CONSTANTS_FLAT), WIDTH)
)
MDS_CIRC = _array("MDS_CIRC")
MDS_DIAG = _array("MDS_DIAG")

# These expected vectors are independent of the constants header's copies.
KNOWN_ANSWERS = (
    (
        (0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000),
        (0x3c18a9786cb0b359, 0xc4055e3364a246c3, 0x7953db0ab48808f4, 0xc71603f33a1144ca, 0xd7709673896996dc, 0x46a84e87642f44ed, 0xd032648251ee0b3c, 0x1c687363b207df62, 0xdf8565563e8045fe, 0x40f5b37ff4254dae, 0xd070f637b431067c, 0x1792b1c4342109d7),
    ),
    (
        (0x0000000000000000, 0x0000000000000001, 0x0000000000000002, 0x0000000000000003, 0x0000000000000004, 0x0000000000000005, 0x0000000000000006, 0x0000000000000007, 0x0000000000000008, 0x0000000000000009, 0x000000000000000a, 0x000000000000000b),
        (0xd64e1e3efc5b8e9e, 0x53666633020aaa47, 0xd40285597c6a8825, 0x613a4f81e81231d2, 0x414754bfebd051f0, 0xcb1f8980294a023f, 0x6eb2a9e4d54a9d0f, 0x1902bc3af467e056, 0xf045d5eafdc6021f, 0xe4150f77caaa3be5, 0xc9bfd01d39b50cce, 0x5c0a27fcb0e1459b),
    ),
    (
        (0xffffffff00000000, 0xffffffff00000000, 0xffffffff00000000, 0xffffffff00000000, 0xffffffff00000000, 0xffffffff00000000, 0xffffffff00000000, 0xffffffff00000000, 0xffffffff00000000, 0xffffffff00000000, 0xffffffff00000000, 0xffffffff00000000),
        (0xbe0085cfc57a8357, 0xd95af71847d05c09, 0xcf55a13d33c1c953, 0x95803a74f4530e82, 0xfcd99eb30a135df1, 0xe095905e913a3029, 0xde0392461b42919b, 0x7d3260e24e81d031, 0x10d3d0465d9deaa0, 0xa87571083dfc2a47, 0xe18263681e9958f8, 0xe28e96f1ae5e60d3),
    ),
    (
        (0x8ccbbbea4fe5d2b7, 0xc2af59ee9ec49970, 0x90f7e1a9e658446a, 0xdcc0630a3ab8b1b8, 0x7ff8256bca20588c, 0x5d99a7ca0c44ecfb, 0x48452b17a70fbee3, 0xeb09d654690b6c88, 0x4a55d3a39c676a88, 0xc0407a38d2285139, 0xa234bac9356386d1, 0xe1633f2bad98a52f),
        (0xa89280105650c4ec, 0xab542d53860d12ed, 0x5704148e9ccab94f, 0xd3a826d4b62da9f5, 0x8a7a6ca87892574f, 0xc7017e1cad1a674e, 0x1f06668922318e34, 0xa3b203bc8102676f, 0xfcc781b0ce382bf2, 0x934c69ff3ed14ba5, 0x504688a5996e8f13, 0x401f3f2ed524a2ba),
    ),
)


def round_trace(state):
    """Return the input followed by all 30 post-MDS round states (31 tuples)."""
    state = tuple(state)
    if len(state) != WIDTH or any(type(x) is not int or not 0 <= x < P for x in state):
        raise ValueError("Poseidon input must contain 12 canonical Goldilocks integers")
    trace = [state]
    for round_index, constants in enumerate(ROUND_CONSTANTS):
        shifted = [(value + constant) % P for value, constant in zip(state, constants)]
        full = round_index < FULL_ROUNDS // 2 or round_index >= FULL_ROUNDS // 2 + PARTIAL_ROUNDS
        nonlinear = [pow(value, 7, P) if full or lane == 0 else value
                     for lane, value in enumerate(shifted)]
        # Use a direct integer matrix product; no field backend or GPU code is called.
        state = tuple(
            (sum(MDS_CIRC[column] * nonlinear[(row + column) % WIDTH]
                 for column in range(WIDTH)) + MDS_DIAG[row] * nonlinear[row]) % P
            for row in range(WIDTH)
        )
        trace.append(state)
    return tuple(trace)


def permute(state):
    """Apply the width-12 original Poseidon permutation; return all 12 output lanes."""
    return round_trace(state)[-1]


def self_test():
    if len(_ROUND_CONSTANTS_FLAT) != ROUNDS * WIDTH or len(MDS_CIRC) != WIDTH or len(MDS_DIAG) != WIDTH:
        raise AssertionError("Unexpected Poseidon parameter dimensions")
    parameters = _ROUND_CONSTANTS_FLAT + MDS_CIRC + MDS_DIAG
    fingerprint = hashlib.sha256(struct.pack("<384Q", *parameters)).hexdigest()
    if fingerprint != PARAMETER_SHA256:
        raise AssertionError(f"Pinned Poseidon parameters changed: {fingerprint}")
    for index, (input_state, expected) in enumerate(KNOWN_ANSWERS):
        trace = round_trace(input_state)
        if len(trace) != ROUNDS + 1 or trace[-1] != expected:
            raise AssertionError(f"Poseidon upstream known-answer vector {index} failed")
    expected_inputs = tuple(x for input_state, _ in KNOWN_ANSWERS for x in input_state)
    expected_outputs = tuple(x for _, output_state in KNOWN_ANSWERS for x in output_state)
    if _array("KNOWN_INPUTS") != expected_inputs or _array("KNOWN_OUTPUTS") != expected_outputs:
        raise AssertionError("C++ known answers differ from the pinned upstream vectors")
    return {"poseidon": "plonky2_original", "width": WIDTH, "full_rounds": FULL_ROUNDS,
            "partial_rounds": PARTIAL_ROUNDS, "known_answers_checked": len(KNOWN_ANSWERS),
            "upstream_commit": UPSTREAM_COMMIT}


if __name__ == "__main__":
    print(json.dumps(self_test(), separators=(",", ":")))
