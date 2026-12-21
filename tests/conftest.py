"""
Registers the test tags and starts the 3-rank re-runs of test_parallel.py when the session starts, so
they run beside the serial tests instead of after them, and moves the tests that wait for them to the end.

Every test carries one of two tags (select with -m, e.g. pytest -m verification):
  verification  the test checks derivatives or output values against an analytic, finite-difference or
                reference result
  unit_test     any other test: bookkeeping, caching, validation, file layout, API behaviour
test_parallel.py, which re-runs the other modules under MPI, carries both; the marker expression given
to pytest is passed on to those runs. test_golden.py, the golden-output harness (tests/golden/README.md),
carries `golden` instead and is skipped unless selected (pytest -m golden).

The session stops at once when dragonfly_sim would be imported from another checkout than the one these
tests belong to: the conda environment's editable install points at one checkout, so a sibling git worktree
would otherwise test that checkout's code (source tools/dev/env.sh there).
"""
import os
import pathlib

import pytest


def _check_package_location():
    import dragonfly_sim
    checkout = pathlib.Path(__file__).resolve().parents[1]
    package = pathlib.Path(dragonfly_sim.__file__).resolve().parent
    if checkout not in package.parents:
        raise pytest.UsageError(
            "dragonfly_sim is imported from {}, not from this checkout ({}). Set PYTHONPATH={} "
            "(source tools/dev/env.sh).".format(package, checkout, checkout))


def pytest_configure(config):
    _check_package_location()
    config.addinivalue_line("markers", "verification: checks derivatives or output values against an "
                                       "analytic, finite-difference or reference result")
    config.addinivalue_line("markers", "unit_test: any other test (bookkeeping, caching, validation, "
                                       "file layout, API behaviour)")
    config.addinivalue_line("markers", "golden: the golden-output harness (tests/golden/README.md); runs "
                                       "only when selected with -m golden")


@pytest.hookimpl(trylast=True)       # after -k / -m have deselected
def pytest_collection_modifyitems(config, items):
    if "golden" not in (config.getoption("markexpr") or ""):
        skip = pytest.mark.skip(reason="golden-output harness: select it with -m golden")
        for item in items:
            if item.get_closest_marker("golden") is not None:
                item.add_marker(skip)
    waiting = [i for i in items if "test_parallel.py" in i.nodeid]
    if not waiting:
        return
    items[:] = [i for i in items if i not in waiting] + waiting
    if os.environ.get("DRAGONFLY_PARALLEL_TEST_CHILD") != "1" and not config.option.collectonly:
        import test_parallel
        test_parallel.start_launches(config.getoption("markexpr"))
