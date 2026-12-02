# This file is part of crosci, licensed under the Academic Public License.
# See LICENSE.txt for more details.
# Added 2 December 2026 (DFA fixes): regression cases for the DFA code.
# The stored outputs in data/golden_dfa_upstream.npz were produced by
# unmodified crosci (upstream main at 22d4cba, version 0.1.13.dev2) with
# make_golden.py.
import contextlib
import io

import numpy as np

# make_golden.py sets this when it runs against upstream 22d4cba, whose C
# core sizes its buffer from the LAST window and so must not be given
# unsorted windows: there the windows are run sorted and deduplicated and
# the results put back in the caller's order (what the fixed run_DFA
# returns).
UPSTREAM_SORTED = False

# Short recordings (round 2): 2 channels at 250 Hz, durations in seconds.
SHORT_SECONDS = (20, 25, 31, 31.9)


def _short_key(secs):
    return "rec_%s" % str(secs).replace(".", "_")


def signals():
    rng = np.random.default_rng(20261202)
    n = 30000
    white = rng.standard_normal(n)
    ar = np.zeros(n)
    e = rng.standard_normal(n)
    for i in range(1, n):
        ar[i] = 0.95 * ar[i - 1] + e[i]
    return {
        "white": white,
        "random_walk": np.cumsum(rng.standard_normal(n)),
        "ar1": ar,
        "envelope": np.abs(rng.standard_normal(n)) + 5.0,
        "multi": rng.standard_normal((4, 20000)),
        "eeg_like": rng.standard_normal((2, 250 * 80)),
        "int16": rng.integers(-2000, 2000, n).astype(np.int16),
        "float32": rng.standard_normal(n).astype(np.float32),
        "short": rng.standard_normal(4500),
        "constant": np.ones(5000),
        **short_signals(),
    }


def short_signals():
    rng = np.random.default_rng(20261203)
    return {
        _short_key(secs): rng.standard_normal((2, int(round(secs * 250))))
        for secs in SHORT_SECONDS
    }


def _dfa(sig, *a, **k):
    from crosci.biomarkers import DFA

    x = sig if sig.ndim == 2 else sig[None]
    return DFA(x, *a, **k)


def cases():
    """name -> callable(signals) -> tuple of arrays."""
    from crosci.run_DFA import run_DFA

    def core(name, windows, overlap):
        def f(s):
            x = np.asarray(s[name], dtype=np.float64)
            w = np.array(windows)
            if not UPSTREAM_SORTED:
                return run_DFA(x - x.mean(), 1, overlap, w)
            u = np.unique(w)
            _, F = run_DFA(x - x.mean(), 1, overlap, u)
            return w, F[np.searchsorted(u, w)]

        return f

    def band(name, fs, rng_, which):
        def f(s):
            from crosci.biomarkers import compute_band_biomarkers

            with contextlib.redirect_stdout(io.StringIO()):
                out = compute_band_biomarkers(
                    s[name], fs, rng_, biomarkers_to_compute=which
                )
            return tuple(out[k] for k in which)

        return f

    def spectrum(name, fs, rng_, which):
        def f(s):
            from crosci.biomarkers import compute_spectrum_biomarkers

            with contextlib.redirect_stdout(io.StringIO()):
                out = compute_spectrum_biomarkers(
                    s[name], fs, rng_, biomarkers_to_compute=which
                )
            return tuple(out[k] for k in which)

        return f

    c = {
        "dfa_white_250": lambda s: _dfa(s["white"], 250, [1, 30], [0.1, 100]),
        "dfa_white_250_nooverlap": lambda s: _dfa(
            s["white"], 250, [1, 30], [0.1, 100], overlap=False
        ),
        "dfa_rw_100": lambda s: _dfa(s["random_walk"], 100, [1, 100], [0.1, 250]),
        "dfa_ar1_1000": lambda s: _dfa(s["ar1"], 1000, [0.5, 10], [0.1, 20]),
        "dfa_env_256": lambda s: _dfa(s["envelope"], 256, [1, 20], [0.5, 100]),
        "dfa_env_float_fs": lambda s: _dfa(s["envelope"], 256.0, [1, 20], [0.5, 100]),
        "dfa_env_python": lambda s: _dfa(
            s["envelope"], 100, [1, 20], [0.1, 100], runtime="python"
        ),
        "dfa_multi_bad": lambda s: _dfa(
            s["multi"], 100, [1, 30], [0.1, 100], bad_idxes=[2]
        ),
        "dfa_int16": lambda s: _dfa(s["int16"], 250, [1, 30], [0.1, 100]),
        "dfa_float32": lambda s: _dfa(s["float32"], 250, [1, 30], [0.1, 100]),
        "dfa_fs20_two_sample": lambda s: _dfa(s["white"], 20, [1, 100], [0.1, 1000]),
        "dfa_snap": lambda s: _dfa(s["white"], 100, [1.005, 30], [0.1, 100]),
        "dfa_constant": lambda s: _dfa(s["constant"], 100, [1, 10], [1, 10]),
        # round 2: really unsorted (they were ascending), and from 3 samples
        "core_white_overlap": core("white", [29999, 3, 1000, 17, 4, 64, 10], True),
        "core_white_nooverlap": core("white", [15000, 3, 29999, 100, 5], False),
        "core_dup_unsorted": core("ar1", [400, 10, 50, 10, 50], True),
        "band_alpha_dfa_fei": band("eeg_like", 250, [8, 13], ["DFA", "fEI"]),
        "band_beta_dfa": band("eeg_like", 250, [13, 30], ["DFA"]),
        "spectrum_dfa_power": spectrum(
            "eeg_like", 250, [8, 16], ["relative_power", "DFA", "fEI"]
        ),
    }
    # round 2: short recordings (upstream: power and fE/I finite, DFA NaN
    # when the largest DFA window does not fit)
    for secs in SHORT_SECONDS:
        k = _short_key(secs)
        c["band_short_%s" % k] = band(k, 250, [8, 13], ["DFA", "fEI"])
        c["band_short_fei_only_%s" % k] = band(k, 250, [8, 13], ["fEI"])
        c["spectrum_short_%s" % k] = spectrum(
            k, 250, [8, 16], ["absolute_power_db", "relative_power", "DFA", "fEI"]
        )
    return c


def run_all(names=None):
    import warnings

    s = signals()
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, f in cases().items():
            if names is not None and name not in names:
                continue
            for i, arr in enumerate(f(s)):
                out[f"{name}__{i}"] = np.asarray(arr)
    return out
