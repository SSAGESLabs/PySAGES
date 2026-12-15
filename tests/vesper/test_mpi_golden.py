# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""Runs the MPI golden check (``mpi_golden_check.py``) under ``mpirun`` on 2 and 3 ranks."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from .test_golden import _environment_mismatch

pytest.importorskip("mpi4py")

SCRIPT = Path(__file__).with_name("mpi_golden_check.py")


def _mpirun():
    beside = Path(sys.executable).with_name("mpirun")
    return str(beside) if beside.exists() else shutil.which("mpirun")


@pytest.mark.skipif(_mpirun() is None, reason="mpirun is not available")
@pytest.mark.parametrize("ranks", [2, 3])
def test_mpi_ladders_match_the_references(ranks):
    mismatch = _environment_mismatch()
    if mismatch:
        pytest.skip("reference outputs need the same environment: " + "; ".join(mismatch))
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    run = subprocess.run(
        [_mpirun(), "-n", str(ranks), sys.executable, str(SCRIPT)],
        timeout=1200,
        env=env,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout + run.stderr
