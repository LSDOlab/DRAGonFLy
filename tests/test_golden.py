"""
The golden-output harness (tests/golden/README.md): every case, at every rank count it was recorded at, run in
a fresh process and compared with tests/golden/data under the recorded tolerance classes.

Opt-in, because it takes minutes and starts its own mpirun: pytest tests/test_golden.py -m golden
"""
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

GOLDEN = pathlib.Path(__file__).resolve().parent / "golden"
sys.path.insert(0, str(GOLDEN))

from golden_cases import CASES  # noqa: E402
from fingerprint import load, compare  # noqa: E402

pytestmark = [pytest.mark.golden]

PARAMS = [(case, n) for case, (_, ranks) in CASES.items() for n in ranks]


@pytest.mark.parametrize("case, ranks", PARAMS, ids=["{}-np{}".format(c, n) for c, n in PARAMS])
def test_matches_golden(case, ranks, tmp_path):
    golden = GOLDEN / "data" / "{}.np{}.npz".format(case, ranks)
    if not golden.exists():
        pytest.skip("no golden recorded for {} at {} ranks".format(case, ranks))
    if ranks > 1 and shutil.which("mpirun") is None:
        pytest.skip("mpirun is not available")
    output = tmp_path / "fingerprint.npz"
    cmd = [sys.executable, str(GOLDEN / "run_case.py"), case, str(output), "--workdir", str(tmp_path)]
    if ranks > 1:
        cmd = ["mpirun", "-n", str(ranks)] + cmd
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=3600)
    assert proc.returncode == 0, (proc.stdout[-4000:] + proc.stderr[-4000:])
    new, _, _ = load(output)
    values, classes, _ = load(golden)
    problems = compare(new, values, classes)
    assert not problems, "\n".join("{}: {}".format(key, message) for key, message in problems)
