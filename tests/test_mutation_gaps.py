# This file is part of crosci, licensed under the Academic Public License.
# See LICENSE.txt for more details.
# Added 2 December 2026: tests closing mutation gaps found in the final
# checks (the Python runtime's length check, the short-recording boundary
# of compute_band_biomarkers, the drop warning's stacklevel).
import contextlib
import io
import warnings

import numpy as np
import pytest

from crosci.biomarkers import (
    DFA,
    _dfa_window_sizes,
    compute_band_biomarkers,
    get_DFA_fitting_interval,
)


def test_python_runtime_too_short_signal_raises():
    x = np.random.default_rng(0).standard_normal((1, 2000))
    with pytest.raises(ValueError, match="largest DFA window"):
        DFA(x, 100, [1, 10], [0.1, 30], runtime="python")


def test_python_runtime_signal_as_long_as_largest_window():
    largest = _dfa_window_sizes(100, [0.1, 30])[-1]
    x = np.random.default_rng(0).standard_normal((1, largest))
    a, w, F, _ = DFA(x, 100, [1, 10], [0.1, 30], runtime="python")
    assert w[-1] == largest
    assert np.isfinite(a[0])


def band_dfa(n_samples):
    x = np.random.default_rng(3).standard_normal((1, n_samples))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        with contextlib.redirect_stdout(io.StringIO()):
            out = compute_band_biomarkers(
                x, 100, [8, 13], biomarkers_to_compute=["DFA"]
            )
    nan_warnings = [
        r for r in rec if "is NaN: the largest DFA window" in str(r.message)
    ]
    return out["DFA"][0], nan_warnings


def boundary_samples():
    # the envelope is the recording less 1 s (100 samples) at each edge
    interval = get_DFA_fitting_interval([8, 13])
    return _dfa_window_sizes(100, interval)[-1] + 2 * 100


def test_band_recording_at_boundary_gives_finite_dfa():
    dfa, nan_warnings = band_dfa(boundary_samples())
    assert np.isfinite(dfa)
    assert nan_warnings == []


def test_band_recording_one_sample_short_gives_nan_dfa():
    dfa, nan_warnings = band_dfa(boundary_samples() - 1)
    assert np.isnan(dfa)
    assert len(nan_warnings) == 1


def test_drop_warning_points_at_the_caller():
    x = np.random.default_rng(1).standard_normal((1, 6000))
    with pytest.warns(RuntimeWarning, match="dropped from the grid") as rec:
        DFA(x, 20, [0.1, 10], [0.1, 100])
    drops = [r for r in rec if "dropped from the grid" in str(r.message)]
    assert drops[0].filename == __file__
