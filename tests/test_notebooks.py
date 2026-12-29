# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 Antoine COLLET

"""Check that the marimo notebooks and the benchmark script can be executed."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run_script(*args: str) -> str:
    """Run a script and return its standard output."""
    res = subprocess.run(
        [sys.executable, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    assert res.returncode == 0, res.stderr.decode()
    return res.stdout.decode()


@pytest.mark.parametrize("name", ("tutorials", "benchmarks"))
def test_notebook(name: str) -> None:
    pytest.importorskip("marimo")
    pytest.importorskip("matplotlib")
    # A script fails if one of the cells fails
    run_script(str(ROOT / "notebooks" / f"{name}.py"))


@pytest.mark.parametrize("fmt, rule", (("rst", "====="), ("md", "| :---")))
def test_benchmark_script(fmt: str, rule: str) -> None:
    script = str(ROOT / "dev" / "benchmark_backends.py")
    args = "--sizes 10 200 --iterations 3 --trials 1 --libraries numpy --format"
    out = run_script(script, *args.split(), fmt)
    assert rule in out
    for text in ("Rosenbrock", "SciPy", "NumPy", "- **Processor**", "- **Libraries**"):
        assert text in out
