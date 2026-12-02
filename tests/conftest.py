# This file is part of crosci, licensed under the Academic Public License.
# See LICENSE.txt for more details.
# Added 2 December 2026 (DFA fixes): pytest set-up for crosci's tests.
# One OpenMP thread (forced, also over an exported value), as the stored
# upstream outputs were made; more threads change the summation order of the
# C core and its last bits. The regression test compares with tolerances
# (rtol 1e-12, atol 1e-13), not bit for bit.
import os
import subprocess
import sys

os.environ["OMP_NUM_THREADS"] = "1"

import pytest  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


@pytest.fixture
def isolated():
    """Run code in a fresh interpreter (for calls that could crash the
    process on a faulty build). Returns (returncode, stdout, stderr)."""

    def run(code, timeout=60):
        env = dict(
            os.environ,
            OMP_NUM_THREADS="1",
            PYTHONPATH=os.pathsep.join([HERE] + sys.path),
        )
        r = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
        return r.returncode, r.stdout, r.stderr

    return run
