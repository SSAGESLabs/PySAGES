# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Bitwise comparison of VESPER runs against the stored reference outputs.

Each configuration of ``golden_configs`` is run on a fake system by the host-side harness and
compared, array by array, with the reference in ``golden/``. The comparison is only meaningful
when jax, jaxlib, numpy and the backend are those the references were produced with; otherwise
the tests are skipped.
"""

import json
import os

import jax
import jaxlib
import numpy
import pytest

from pysages.methods.vesper import replicas

from . import golden_configs, harness
from .generate_golden import run_config

GOLDEN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden")


def _environment_mismatch():
    """Lists the differences between this environment and the one of the references."""
    with open(os.path.join(GOLDEN_DIR, "MANIFEST.json")) as manifest_file:
        manifest = json.load(manifest_file)
    current = dict(
        jax=jax.__version__,
        jaxlib=jaxlib.__version__,
        numpy=numpy.__version__,
        platform=jax.default_backend(),
        x64=bool(jax.config.jax_enable_x64),
    )
    return [
        f"{key}: reference {manifest[key]!r}, here {value!r}"
        for key, value in current.items()
        if manifest[key] != value
    ]


@pytest.mark.parametrize("name", list(golden_configs.CONFIGS))
def test_golden(name):
    mismatch = _environment_mismatch()
    if mismatch:
        pytest.skip("reference outputs need the same environment: " + "; ".join(mismatch))

    arrays, _ = run_config(replicas, golden_configs.CONFIGS[name], harness)
    with numpy.load(os.path.join(GOLDEN_DIR, name + ".npz"), allow_pickle=False) as data:
        reference = {key: data[key] for key in data.files}

    assert sorted(arrays) == sorted(reference)
    different = [
        key for key in sorted(arrays) if not harness.compare_arrays(reference[key], arrays[key])[0]
    ]
    assert not different, f"arrays that differ from the reference: {different}"
