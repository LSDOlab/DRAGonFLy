"""
Checks of the installed dependencies that the package makes when it is imported.
"""
import os
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

pytestmark = [pytest.mark.unit_test]


def test_meshwarping_refuses_a_csdl_alpha_without_ordered_callbacks():
    """An older csdl_alpha runs custom-operation callbacks out of order under MPI, which gives
    wrong gradients. The import check is an exception, not an assert, so it also holds under
    python -O. (Run from the repository root, so the subprocess imports this checkout.)"""
    code = ("import csdl_alpha as csdl\n"
            "for cls in csdl.CustomExplicitOperation.__mro__:\n"
            "    if 'ordered_callbacks' in vars(cls):\n"
            "        delattr(cls, 'ordered_callbacks')\n"
            "import dragonfly_sim.core.meshwarping\n")
    result = subprocess.run([sys.executable, "-O", "-c", code], cwd=REPO, capture_output=True, text=True,
                            timeout=300)
    assert result.returncode != 0
    assert "ImportError: csdl_alpha is too old" in result.stderr, result.stderr[-2000:]
