# This file is part of crosci, licensed under the Academic Public License.
# See LICENSE.txt for more details.
# Added 2 December 2026 (DFA fixes, round 3): the source distribution
# leaves out the test data (tests/data, the stored upstream outputs).
import os
import subprocess
import sys
import tarfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_sdist_excludes_test_data(tmp_path):
    pytest.importorskip("build")
    r = subprocess.run(
        [sys.executable, "-m", "build", "--sdist", "--outdir", str(tmp_path), ROOT],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    (sdist,) = tmp_path.glob("*.tar.gz")
    with tarfile.open(sdist) as tar:
        names = tar.getnames()
    assert names
    leaked = [n for n in names if "/tests/data/" in n or n.endswith("/tests/data")]
    assert not leaked, leaked[:10]
