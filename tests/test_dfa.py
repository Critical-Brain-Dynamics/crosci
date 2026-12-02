# This file is part of crosci, licensed under the Academic Public License.
# See LICENSE.txt for more details.
# Added 2 December 2026 (DFA fixes): tests for the DFA input checks and
# edge cases (F1-F8), and round 2 (integer length check, 2-sample windows,
# a fit range with fewer than 2 windows).
import ast
import contextlib
import io
import re
import warnings

import numpy as np
import pytest

from crosci.biomarkers import DFA, compute_band_biomarkers
from crosci.run_DFA import run_DFA


def reference_F(x, w, overlap=True):
    """F(w) from the definition: mean of per-window RMS residuals of a
    line fit to the profile; window starts 0, step, ... < N - w (one window
    when w == N)."""
    y = np.cumsum(np.asarray(x, float) - np.mean(x))
    step = w // 2 if overlap else w
    starts = list(range(0, y.size - w, step)) or ([0] if w == y.size else [])
    t = np.arange(w) - (w - 1) / 2
    rms = []
    for j in starts:
        s = y[j : j + w] - y[j : j + w].mean()
        r = s - (t @ s / (t @ t)) * t
        rms.append(np.sqrt(np.mean(r * r)))
    return np.mean(rms)


# F4 -------------------------------------------------------------------


def test_empty_window_list_raises(isolated):
    rc, out, _ = isolated(
        "import numpy as np\nfrom crosci.run_DFA import run_DFA\n"
        "try:\n    run_DFA(np.zeros(100),1,True,np.array([],dtype=np.int64))\n"
        "except ValueError as e:\n    print('VE', e)\n"
    )
    assert rc == 0 and "VE window_sizes is empty" in out


# F2 -------------------------------------------------------------------


def test_unsorted_windows_are_safe_and_in_input_order(isolated):
    code = (
        "import numpy as np\nfrom crosci.run_DFA import run_DFA\n"
        "x=np.random.default_rng(0).standard_normal(4000);x-=x.mean()\n"
        "w,F=run_DFA(x,1,True,np.array([2000,500,10,500]))\n"
        "print(repr(w.tolist()),repr(F.tolist()))"
    )
    rc, out, _ = isolated(code)
    assert rc == 0
    w_text, F_text = out.strip().split("] ", 1)
    assert ast.literal_eval(w_text + "]") == [2000, 500, 10, 500]
    F = ast.literal_eval(F_text)
    x = np.random.default_rng(0).standard_normal(4000)
    expected = [reference_F(x, k) for k in (2000, 500, 10, 500)]
    np.testing.assert_allclose(F, expected, rtol=1e-10)


@pytest.mark.parametrize("windows", [[0, 10], [-5, 10], [10, 101]])
def test_windows_out_of_range_raise(isolated, windows):
    rc, out, _ = isolated(
        "import numpy as np\nfrom crosci.run_DFA import run_DFA\n"
        "try:\n"
        f"    run_DFA(np.zeros(100),1,True,np.array({windows}))\n"
        "except ValueError as e:\n    print('VE', e)\n"
    )
    assert rc == 0 and "VE" in out


def test_float_windows_still_rejected():
    with pytest.raises(TypeError):
        run_DFA(np.zeros(100), 1, True, np.array([10.5]))


# F1 -------------------------------------------------------------------


@pytest.mark.parametrize("overlap", [True, False])
def test_window_equal_to_length_is_one_window(overlap):
    x = np.random.default_rng(2).standard_normal(1000)
    _, F = run_DFA(x - x.mean(), 1, overlap, np.array([10, 1000]))
    assert F[1] == pytest.approx(reference_F(x, 1000, overlap), rel=1e-10)


# F5 -------------------------------------------------------------------


@pytest.mark.parametrize("overlap", [True, False])
def test_one_sample_window_raises(isolated, overlap):
    rc, out, _ = isolated(
        "import numpy as np\nfrom crosci.run_DFA import run_DFA\n"
        "try:\n"
        f"    run_DFA(np.zeros(100),1,{overlap},np.array([1,10]))\n"
        "except ValueError as e:\n    print('VE', e)\n"
    )
    assert rc == 0 and "VE" in out


# Round 3 (owner): windows of 1 and 2 samples on the grid are dropped with
# a RuntimeWarning, in both runtimes; DFA raises only when no window of 3
# samples or more remains.


@pytest.mark.parametrize("runtime", ["c", "python"])
def test_public_grid_with_one_sample_window_drops_it_with_warning(runtime):
    x = np.random.default_rng(1).standard_normal((1, 20000))
    with pytest.warns(RuntimeWarning, match="sample"):
        a, w, F, _ = DFA(x, 10, [1, 100], [0.1, 1000], runtime=runtime)
    assert w.min() >= 3
    np.testing.assert_array_equal(w, grid(10, [0.1, 1000]))
    assert np.all(np.isfinite(F))
    assert a[0] == pytest.approx(
        expected_alpha(x[0], 10, [1, 100], [0.1, 1000]), rel=1e-9
    )


@pytest.mark.parametrize("runtime", ["c", "python"])
def test_grid_of_only_short_windows_raises(runtime):
    # fs = 10 Hz, 0.1-0.2 s: windows of 1 and 2 samples only
    x = np.random.default_rng(1).standard_normal((1, 2000))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError):
            DFA(x, 10, [0.1, 0.2], [0.1, 0.2], runtime=runtime)


# Round 2: a line through two points fits exactly, so F(2) is rounding
# noise (about 1e-15) and, when the fit range starts there, it pulled the
# exponent of white noise to 2.137. 2-sample windows are dropped from the
# grid, as the fit used to skip 1-sample windows.


@pytest.mark.parametrize("runtime", ["c", "python"])
def test_two_sample_windows_dropped_from_grid(runtime):
    x = np.random.default_rng(1).standard_normal((1, 6000))
    with pytest.warns(RuntimeWarning, match="sample"):
        a, w, F, _ = DFA(x, 20, [0.1, 10], [0.1, 100], runtime=runtime)
    assert 2 not in w.tolist()
    assert w[0] == 3
    assert np.all(np.isfinite(F))
    assert abs(a[0] - 0.5) < 0.1


def test_two_sample_windows_dropped_runtimes_agree():
    x = np.random.default_rng(1).standard_normal((1, 6000))
    with pytest.warns(RuntimeWarning, match="sample"):
        c = DFA(x, 20, [0.1, 10], [0.1, 100], runtime="c")
    with pytest.warns(RuntimeWarning, match="sample"):
        p = DFA(x, 20, [0.1, 10], [0.1, 100], runtime="python")
    np.testing.assert_array_equal(c[1], p[1])
    np.testing.assert_allclose(c[2], p[2], rtol=1e-9)
    np.testing.assert_allclose(c[0], p[0], rtol=1e-9)


def test_two_sample_windows_dropped_equals_fit_from_three():
    # dropping w = 2 is the same as fitting from w = 3 (0.15 s)
    x = np.random.default_rng(1).standard_normal((1, 6000))
    with pytest.warns(RuntimeWarning, match="sample"):
        a = DFA(x, 20, [0.1, 10], [0.1, 100])[0]
    b = DFA(x, 20, [0.15, 10], [0.15, 100])[0]
    np.testing.assert_allclose(a, b, rtol=1e-12)


# F3 -------------------------------------------------------------------

# Round 2: the length check compares the largest window actually used (an
# integer number of samples) with the signal, not compute_interval[1] *
# sampling_frequency (a float: 1.1 * 100 = 110.00000000000001).


def grid(fs, compute_interval):
    """DFA's window grid (from the definition in DFA), 2-sample windows
    and shorter left out."""
    w = np.unique(np.floor(np.logspace(-1, 3, 81) * fs).astype(int))
    lo, hi = compute_interval
    w = w[(w >= lo * fs) & (w <= hi * fs)]
    return w[w >= 3]


def expected_alpha(x, fs, fit, compute):
    """Exponent from the C core's F on the grid and a line fit in log-log
    (for fit ranges whose lower end needs no snapping)."""
    w = grid(fs, compute)
    _, F = run_DFA(x - x.mean(), fs, True, w)
    sel = (w >= fit[0] * fs) & (w <= fit[1] * fs)
    assert np.isclose(w[sel][0], fit[0] * fs), "case would need snapping"
    return np.polyfit(np.log10(w[sel]), np.log10(F[sel]), 1)[0]


def test_length_check_is_integer_110_samples():
    # upstream 22d4cba: 0.62169868...; refused by the float check
    x = np.random.default_rng(0).standard_normal((1, 110))
    a = DFA(x, 100, [0.1, 1], [0.1, 1.1])[0][0]
    assert a == pytest.approx(
        expected_alpha(x[0], 100, [0.1, 1], [0.1, 1.1]), rel=1e-12
    )
    assert a == pytest.approx(0.6216986806419565, rel=1e-12)


RATES = [125, 128, 200, 250, 256, 500, 512, 1000, 1024, 2048]
ENDS = [0.3, 0.7, 1.1, 2.2, 4.4, 4.9, 9.8, 10.0, 11.3]


@pytest.mark.parametrize("fs", RATES)
@pytest.mark.parametrize("end", ENDS)
def test_length_check_signal_of_exactly_the_interval(fs, end):
    # the signal is exactly compute_interval[1] seconds long
    n = int(round(end * fs))
    x = np.random.default_rng(fs).standard_normal((1, n))
    a = DFA(x, fs, [0.1, end], [0.1, end])[0]
    assert np.isfinite(a[0])


@pytest.mark.parametrize("fs", RATES)
@pytest.mark.parametrize("end", ENDS)
def test_length_check_signal_of_exactly_the_largest_window(fs, end):
    # shorter than compute_interval[1], as long as the largest window
    w = grid(fs, [0.1, end])
    x = np.random.default_rng(fs).standard_normal((1, int(w[-1])))
    a, wins, _, _ = DFA(x, fs, [0.1, end], [0.1, end])
    assert wins[-1] == w[-1] == x.shape[1]
    assert np.isfinite(a[0])


def test_too_short_signal_raises():
    with pytest.raises(ValueError, match="longer than the signal"):
        DFA(np.random.default_rng(0).standard_normal((1, 3000)), 200, [1, 10], [1, 100])


def test_signal_exactly_long_enough_passes():
    x = np.random.default_rng(0).standard_normal((1, 2000))
    a = DFA(x, 200, [1, 10], [1, 10])[0]
    assert np.isfinite(a[0])


# F6 -------------------------------------------------------------------


def test_bad_idxes_docstring_says_indices():
    doc = DFA.__doc__
    assert "indices" in doc.split("bad_idxes")[1].split("Returns")[0]
    assert "marked with 1" not in doc


def test_bad_idxes_are_indices():
    x = np.random.default_rng(3).standard_normal((3, 6000))
    a = DFA(x, 100, [1, 10], [1, 10], bad_idxes=[1])[0]
    assert np.isfinite(a[0]) and np.isnan(a[1]) and np.isfinite(a[2])


# F7 -------------------------------------------------------------------


def _band(x, fs):
    with contextlib.redirect_stdout(io.StringIO()):
        return compute_band_biomarkers(x, fs, [8, 13], biomarkers_to_compute=["DFA"])[
            "DFA"
        ]


def test_band_accepts_integral_float_fs():
    x = np.random.default_rng(0).standard_normal((1, 250 * 70))
    np.testing.assert_array_equal(_band(x, 250.0), _band(x, 250))


def test_band_integral_float_fs_with_fei():
    x = np.random.default_rng(0).standard_normal((1, 250 * 70))
    which = ["DFA", "fEI"]
    with contextlib.redirect_stdout(io.StringIO()):
        a = compute_band_biomarkers(x, 250.0, [8, 13], biomarkers_to_compute=which)
        b = compute_band_biomarkers(x, 250, [8, 13], biomarkers_to_compute=which)
    for k in which:
        np.testing.assert_array_equal(a[k], b[k])


@pytest.mark.parametrize("fs", [float("nan"), 0, -250])
def test_band_rejects_invalid_fs_before_filtering(fs, monkeypatch):
    import crosci.biomarkers as bm

    def no_filter(*a, **k):
        raise AssertionError("filtered before checking fs")

    monkeypatch.setattr(bm.mne.filter, "filter_data", no_filter)
    x = np.random.default_rng(0).standard_normal((1, 250 * 70))
    with pytest.raises(ValueError, match="sampling_frequency"):
        bm.compute_band_biomarkers(x, fs, [8, 13], biomarkers_to_compute=["DFA"])


def test_band_rejects_fractional_fs_before_filtering(monkeypatch):
    import crosci.biomarkers as bm

    def no_filter(*a, **k):
        raise AssertionError("filtered before checking fs")

    monkeypatch.setattr(bm.mne.filter, "filter_data", no_filter)
    x = np.random.default_rng(0).standard_normal((1, 250 * 70))
    with pytest.raises(ValueError, match="whole number"):
        bm.compute_band_biomarkers(x, 250.5, [8, 13], biomarkers_to_compute=["DFA"])


def test_band_rejects_non_integral_fs():
    x = np.random.default_rng(0).standard_normal((1, 250 * 70))
    with pytest.raises(ValueError, match="whole number"):
        _band(x, 250.5)


# F8 -------------------------------------------------------------------


def test_constant_signal_warns_nan():
    with pytest.warns(RuntimeWarning, match="not finite"):
        a = DFA(np.ones((1, 2000)), 100, [1, 10], [1, 10])[0]
    assert np.isnan(a[0])


def test_overflow_warns():
    x = 1e300 * np.random.default_rng(7).standard_normal(30000)
    with pytest.warns(RuntimeWarning, match="not finite"):
        a = DFA(x[None], 250, [1, 30], [0.1, 60])[0]
    assert np.isnan(a[0])


def test_finite_result_does_not_warn():
    x = np.random.default_rng(7).standard_normal((2, 30000))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        DFA(x, 250, [1, 30], [0.1, 60], bad_idxes=[1])


# Inputs upstream 22d4cba (0.1.13.dev2) accepted ------------------------


def test_compute_interval_beyond_signal_uses_largest_window():
    # round 2: compute_interval[1] = 50 s exceeds the 45 s signal, but the
    # largest grid window (4466 samples) fits; upstream 22d4cba gave 0.5312
    x = np.random.default_rng(1).standard_normal((1, 4500))
    a = DFA(x, 100, [1, 30], [0.1, 50])[0][0]
    assert a == pytest.approx(expected_alpha(x[0], 100, [1, 30], [0.1, 50]), rel=1e-12)
    assert a == pytest.approx(0.5312334791029405, rel=1e-12)


def test_one_sample_window_on_grid_dropped():
    # upstream 22d4cba: fs = 10 Hz from 0.1 s puts w = 1 on the grid
    # (zero-step loop, undefined behaviour); alpha came out finite because
    # the fit skipped it. Round 3: w = 1 (and w = 2) are dropped with a
    # warning; the result equals the one without them.
    x = np.random.default_rng(1).standard_normal((1, 20000))
    with pytest.warns(RuntimeWarning, match="sample"):
        a = DFA(x, 10, [1, 100], [0.1, 1000])[0]
    assert a[0] == pytest.approx(
        expected_alpha(x[0], 10, [1, 100], [0.1, 1000]), rel=1e-12
    )


# Round 2: a fit range with fewer than 2 windows ------------------------
# (upstream returned an arbitrary exponent from a degenerate polyfit)


def _fit_warnings(rec):
    return [
        m
        for m in rec
        if re.search(r"\bfit", str(m.message))
        and not issubclass(m.category, np.exceptions.RankWarning)
    ]


@pytest.mark.parametrize("runtime", ["c", "python"])
@pytest.mark.parametrize("fit", [[1, 1], [1.01, 1.02]])
def test_fit_range_with_fewer_than_two_windows_is_nan(fit, runtime):
    x = np.random.default_rng(1).standard_normal((1, 6000))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        a, _, _, b = DFA(x, 100, fit, [1, 10], runtime=runtime)
    assert np.isnan(a[0]) and np.isnan(b[0])
    assert _fit_warnings(rec), [str(m.message) for m in rec]
    assert not any(issubclass(m.category, np.exceptions.RankWarning) for m in rec)


def test_fit_range_with_one_window_warns_with_pytest_warns():
    x = np.random.default_rng(1).standard_normal((1, 6000))
    with pytest.warns((UserWarning, RuntimeWarning), match=r"\bfit"):
        a = DFA(x, 100, [1, 1], [1, 10])[0]
    assert np.isnan(a[0])


def test_fit_range_with_two_windows_is_finite():
    # grid at 100 Hz: 100, 112 samples
    x = np.random.default_rng(1).standard_normal((1, 6000))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        a = DFA(x, 100, [1, 1.12], [1, 10])[0]
    assert np.isfinite(a[0])
    assert not _fit_warnings(rec)


# The Python runtime -------------------------------------------------------


def test_python_runtime_window_equal_to_length():
    x = np.random.default_rng(2).standard_normal((1, 1000))
    _, w, F, _ = DFA(x, 100, [1, 10], [1, 10], runtime="python")
    assert w[-1] == 1000
    assert F[0, -1] == pytest.approx(reference_F(x[0], 1000), rel=1e-10)


def test_python_runtime_one_sample_window_dropped():
    x = np.random.default_rng(1).standard_normal((1, 20000))
    with pytest.warns(RuntimeWarning, match="sample"):
        a, w, _, _ = DFA(x, 10, [1, 100], [0.1, 100], runtime="python")
    assert w.min() >= 3
    assert a[0] == pytest.approx(
        expected_alpha(x[0], 10, [1, 100], [0.1, 100]), rel=1e-9
    )


def test_python_runtime_grid_of_one_sample_window_raises():
    # a grid of one window, w = 1: nothing of 3 samples or more remains
    x = np.random.default_rng(1).standard_normal((1, 20000))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError):
            DFA(x, 10, [0.1, 0.1], [0.1, 0.1], runtime="python")


# The C core called directly (guards for callers other than run_DFA) -------

_C_CALL = """
import ctypes, glob, math, os, crosci
so = glob.glob(os.path.join(os.path.dirname(crosci.__file__), "run_DFA*"))
lib = ctypes.CDLL([p for p in so if not p.endswith(("pyx", ".c"))][0])
lib.dfa.restype = ctypes.POINTER(ctypes.c_double)
lib.dfa.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_long,
                    ctypes.POINTER(ctypes.c_long), ctypes.c_int, ctypes.c_double]
lib.free.argtypes = [ctypes.c_void_p]
def call(n, rs, overlap):
    seq = (ctypes.c_double * n)(*[math.sin(i) for i in range(n)])
    r = (ctypes.c_long * max(len(rs), 1))(*rs)
    p = lib.dfa(seq, n, r, len(rs), overlap)
    if not p:
        return None
    out = [p[i] for i in range(len(rs))]
    lib.free(p)
    return out
"""


@pytest.mark.parametrize(
    "call, expect",
    [
        ("call(100, [], 0.5)", "None"),
        (
            "[math.isnan(v) for v in call(100, [1, 10, 0, -3, 101], 0.5)]",
            "[True, False, True, True, True]",
        ),
        ("[math.isnan(v) for v in call(100, [1, 10], 0.0)]", "[True, False]"),
    ],
)
def test_c_core_guards(isolated, call, expect):
    rc, out, err = isolated(_C_CALL + "print(%s)\n" % call)
    assert rc == 0, err
    assert out.strip() == expect


def test_c_core_unsorted_windows_match_definition(isolated):
    # round 2: compared with F from the definition, not only isfinite. The
    # core is given sin(i) without demeaning; the line fit removes the
    # linear term that demeaning would add to the profile.
    rc, out, err = isolated(_C_CALL + "print(repr(call(3000, [2900, 10, 500], 0.5)))\n")
    assert rc == 0, err
    F = ast.literal_eval(out.strip())
    x = np.sin(np.arange(3000))
    expected = [reference_F(x, w) for w in (2900, 10, 500)]
    np.testing.assert_allclose(F, expected, rtol=1e-8)
