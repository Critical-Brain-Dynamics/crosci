# This file is part of crosci, licensed under the Academic Public License.
# See LICENSE.txt for more details.
# Added 2 December 2026 (DFA fixes). Run ONLY against unmodified crosci
# (upstream 22d4cba, version 0.1.13.dev2), with OMP_NUM_THREADS=1:
#   OMP_NUM_THREADS=1 PYTHONPATH=<unmodified checkout>/src python tests/make_golden.py
# With case names, only those cases are recomputed and merged into the
# stored file (new signals are added, cases no longer defined are dropped);
# every other stored array is kept and checked to be unchanged:
#   ... python tests/make_golden.py core_white_overlap band_short_rec_20
import os
import platform
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import golden_cases  # noqa: E402
from golden_cases import cases, run_all, signals  # noqa: E402

PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "golden_dfa_upstream.npz"
)

if __name__ == "__main__":
    import crosci  # noqa: F401

    golden_cases.UPSTREAM_SORTED = True
    names = sys.argv[1:]
    s = signals()
    sig = {f"_signal__{k}": v for k, v in s.items()}
    if not names:
        out = run_all()
        meta = f"{platform.platform()}; numpy {np.__version__}"
        np.savez_compressed(
            PATH,
            _meta=np.array(meta),
            _machine=np.array(platform.machine()),
            **sig,
            **out,
        )
        print(meta, len(out), "arrays")
        sys.exit(0)

    unknown = set(names) - set(cases())
    if unknown:
        sys.exit("unknown cases: %s" % sorted(unknown))
    old = dict(np.load(PATH))
    for k, v in sig.items():
        if k in old and not np.array_equal(old[k], v):
            sys.exit("stored signal %s differs from golden_cases.signals()" % k)
    keep = {
        k: v
        for k, v in old.items()
        if k.startswith("_")
        or (k.split("__")[0] in cases() and k.split("__")[0] not in names)
    }
    # check: recompute two untouched cases and require identical output
    probe = [n for n in cases() if n not in names][:2]
    for k, v in run_all(probe).items():
        if not np.array_equal(v, old[k], equal_nan=True):
            sys.exit("untouched case %s does not reproduce on this build" % k)
    new = run_all(names)
    merged = {**keep, **sig, **new}
    merged["_meta"] = np.array(
        "%s; merged %s: %s; numpy %s"
        % (str(old["_meta"]), ", ".join(names), platform.platform(), np.__version__)
    )
    np.savez_compressed(PATH, **merged)
    dropped = sorted(
        {k.split("__")[0] for k in old if not k.startswith("_")} - set(cases())
    )
    print("merged", len(new), "arrays; dropped cases", dropped)
