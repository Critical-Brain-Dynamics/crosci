# This file is part of crosci, licensed under the Academic Public License.
# See LICENSE.txt for more details.
# Added 2 December 2026 (DFA fixes): every output for valid input must
# match unmodified crosci (upstream 22d4cba, version 0.1.13.dev2). The
# stored outputs were made by make_golden.py from that commit (one OpenMP
# thread, macOS arm64). Round 2: everything is compared to a relative
# 1e-12 on every platform (numpy's BLAS, the FFT and MNE change the last
# bits: Accelerate and OpenBLAS builds differ by about 3e-15). Round 3:
# the C core's F (the core_* cases) too, with an absolute tolerance for
# values near zero; no bit-for-bit branch by machine type. Windows of 2 samples are now dropped from the DFA grid,
# so they are left out of the stored windows and F before comparing.
import os
import warnings

import numpy as np
import pytest
from golden_cases import cases

DATA = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "golden_dfa_upstream.npz"
)
if not os.path.exists(DATA):
    pytest.skip(
        "stored upstream outputs (tests/data/golden_dfa_upstream.npz) not present; "
        "they are kept out of the sdist",
        allow_module_level=True,
    )
GOLD = np.load(DATA)
SIGNALS = {
    k.split("__", 1)[1]: GOLD[k] for k in GOLD.files if k.startswith("_signal__")
}
RTOL = 1e-12
# for values near zero (rounding noise of about 1e-15)
ATOL = 1e-13

# DFA cases (outputs: exponent, windows, F, intercept) whose grid holds a
# 2-sample window, which round 2 drops
DROPS_TWO_SAMPLE_WINDOW = {"dfa_fs20_two_sample"}


def _reference(name):
    ref = [GOLD[f"{name}__{i}"] for i in range(10) if f"{name}__{i}" in GOLD.files]
    if name in DROPS_TWO_SAMPLE_WINDOW:
        keep = ref[1] != 2
        assert not keep.all(), "the case no longer has a 2-sample window"
        ref[1] = ref[1][keep]
        ref[2] = ref[2][:, keep]
    return ref


@pytest.mark.parametrize("name", list(cases()))
def test_matches_upstream(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = cases()[name](SIGNALS)
    ref = _reference(name)
    assert len(got) == len(ref)
    for arr, r in zip(got, ref):
        arr = np.asarray(arr)
        assert arr.shape == r.shape and arr.dtype == r.dtype
        if np.issubdtype(r.dtype, np.integer):
            np.testing.assert_array_equal(arr, r)
        else:
            np.testing.assert_allclose(arr, r, rtol=RTOL, atol=ATOL, equal_nan=True)


def test_two_sample_case_still_has_its_window_in_the_file():
    w = GOLD["dfa_fs20_two_sample__1"]
    assert w[0] == 2
