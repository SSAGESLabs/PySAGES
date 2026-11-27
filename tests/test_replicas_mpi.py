# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""Runs the MPI replica check (``replicas_mpi_check.py``) under ``mpirun``."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("mpi4py")

SCRIPT = Path(__file__).with_name("replicas_mpi_check.py")


def _mpirun():
    beside = Path(sys.executable).with_name("mpirun")
    return str(beside) if beside.exists() else shutil.which("mpirun")


@pytest.mark.skipif(_mpirun() is None, reason="mpirun is not available")
@pytest.mark.parametrize("ranks", [2, 3])
def test_replicas_match_single_process(ranks):
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    run = subprocess.run(
        [_mpirun(), "-n", str(ranks), sys.executable, str(SCRIPT)],
        timeout=600,
        env=env,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout + run.stderr
