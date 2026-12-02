# This file is part of crosci, licensed under the Academic Public License.
# See LICENSE.txt for more details.
# Added 2 December 2026 (DFA fixes, round 2): short recordings. Upstream
# 22d4cba (0.1.13.dev2) returned power and fE/I for them, with DFA NaN when
# the largest DFA window did not fit; the first round of fixes raised
# instead. DFA is NaN with a warning only when the largest window actually
# used (in samples) is longer than the envelope (the recording less 1 s at
# each edge); otherwise it is finite. The values themselves are compared
# with upstream in test_regression_upstream.py (cases *_short_rec_*).
import contextlib
import io
import warnings

import numpy as np
import pytest

from crosci.biomarkers import (
    compute_band_biomarkers,
    compute_spectrum_biomarkers,
    get_DFA_fitting_interval,
    get_frequency_bins,
)

FS = 250
SECONDS = [20, 25, 31, 31.9]


def recording(secs):
    return np.random.default_rng(int(secs * 10)).standard_normal(
        (2, int(round(secs * FS)))
    )


def dfa_fits(secs, band):
    """Whether the largest DFA window for the band fits the envelope."""
    lo, hi = get_DFA_fitting_interval(band)
    w = np.unique(np.floor(np.logspace(-1, 3, 81) * FS).astype(int))
    w = w[(w >= lo * FS) & (w <= hi * FS)]
    return w[-1] <= int(round(secs * FS)) - 2 * FS


def _dfa_warnings(rec):
    return [
        m
        for m in rec
        if issubclass(m.category, (UserWarning, RuntimeWarning))
        and "DFA" in str(m.message)
    ]


def test_cases_cover_both_outcomes():
    fits = [dfa_fits(s, [8, 13]) for s in SECONDS]
    assert fits == [False, False, True, True]


@pytest.mark.parametrize("which", [["DFA"], ["fEI"], ["DFA", "fEI"]])
@pytest.mark.parametrize("secs", SECONDS)
def test_band_short_recording(secs, which):
    x = recording(secs)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        with contextlib.redirect_stdout(io.StringIO()):
            out = compute_band_biomarkers(x, FS, [8, 13], biomarkers_to_compute=which)
    assert out["DFA"].shape == (2,)
    if dfa_fits(secs, [8, 13]):
        assert np.all(np.isfinite(out["DFA"]))
    else:
        assert np.all(np.isnan(out["DFA"]))
        assert _dfa_warnings(rec), [str(m.message) for m in rec]
    if "fEI" in which:
        assert out["fEI"].shape == (2,)


@pytest.mark.parametrize("secs", [20, 25])
def test_band_short_recording_warns_with_pytest_warns(secs):
    with pytest.warns((UserWarning, RuntimeWarning), match="DFA"):
        with contextlib.redirect_stdout(io.StringIO()):
            compute_band_biomarkers(
                recording(secs), FS, [8, 13], biomarkers_to_compute=["DFA"]
            )


@pytest.mark.parametrize("secs", [20, 25])
def test_band_short_recording_fei_shape(secs):
    # round 3: fE/I for channels whose DFA is NaN is not pinned (finite or
    # NaN); only its shape
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with contextlib.redirect_stdout(io.StringIO()):
            out = compute_band_biomarkers(
                recording(secs), FS, [8, 13], biomarkers_to_compute=["fEI"]
            )
    fei = np.asarray(out["fEI"])
    assert fei.shape == (2,)
    assert np.issubdtype(fei.dtype, np.floating)


@pytest.mark.parametrize("secs", [20, 25])
def test_spectrum_short_recording_power_unchanged_fei_shape(secs):
    # power does not depend on whether fE/I and DFA are asked for
    x = recording(secs)
    power = ["absolute_power_db", "relative_power"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with contextlib.redirect_stdout(io.StringIO()):
            out = compute_spectrum_biomarkers(x, FS, [8, 16])
            ref = compute_spectrum_biomarkers(
                x, FS, [8, 16], biomarkers_to_compute=power
            )
    for k in power:
        np.testing.assert_array_equal(out[k], ref[k])
    nbins = len(get_frequency_bins([8, 16]))
    assert np.asarray(out["fEI"]).shape == (2, nbins)


@pytest.mark.parametrize("secs", SECONDS)
def test_spectrum_short_recording(secs):
    x = recording(secs)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        with contextlib.redirect_stdout(io.StringIO()):
            out = compute_spectrum_biomarkers(x, FS, [8, 16])
    bins = get_frequency_bins([8, 16])
    for k in ("absolute_power_db", "relative_power"):
        assert np.all(np.isfinite(out[k]))
    for i, band in enumerate(bins):
        if dfa_fits(secs, band):
            assert np.all(np.isfinite(out["DFA"][:, i]))
        else:
            assert np.all(np.isnan(out["DFA"][:, i]))
    if not all(dfa_fits(secs, b) for b in bins):
        assert _dfa_warnings(rec)
