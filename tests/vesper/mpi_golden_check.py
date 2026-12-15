# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Checks that VESPER ladders distributed over MPI ranks reproduce the golden references bit for bit.

Run with ``mpirun -n <ranks> python mpi_golden_check.py [config ...]``. The configurations run on
the fake system of the harness through ``pysages.replicas`` with the replicas spread over the
ranks. Every rank records the arrays of its own replicas; rank 0 gathers them and compares every
array with the reference in ``golden/``. The master method must also be identical on all ranks.
The exit code is nonzero on failure.
"""

import os
import sys

import numpy
from mpi4py import MPI

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import golden_configs  # noqa: E402
import harness  # noqa: E402

COMM = MPI.COMM_WORLD
DEFAULT = ("chignolin_lre", "ladder_perwalker")


def run(name):
    cfg = golden_configs.CONFIGS[name]
    package = __import__("pysages.methods.vesper", fromlist=["replicas"])
    method = harness.build_method(package.replicas, cfg)
    out = harness.run_multi(method, cfg, comm=COMM)
    result = out.pop("__result__")
    assert result is not None and len(result.states) == method.replicas
    mine = harness._key_data(method.key), numpy.asarray(method.initial_params)
    everyone = COMM.allgather(mine)
    for key, params in everyone[1:]:
        assert numpy.array_equal(key, everyone[0][0]), "method key differs between ranks"
        assert numpy.array_equal(params, everyone[0][1]), "initial_params differ between ranks"
    merged = {}
    for part in reversed(COMM.gather(out, root=0) or []):  # rank 0 last: its shared arrays win
        merged.update(part)
    return merged


def main(names):
    ok = True
    for name in names:
        arrays = run(name)
        if COMM.Get_rank() != 0:
            continue
        with numpy.load(os.path.join(HERE, "golden", name + ".npz"), allow_pickle=False) as data:
            reference = {key: data[key] for key in data.files}
        missing = sorted(set(reference) ^ set(arrays))
        print(f"{name} on {COMM.Get_size()} ranks: array names differ: {missing}")
        failed = []
        for key in sorted(reference):
            if key in arrays and not harness.compare_arrays(reference[key], arrays[key])[0]:
                failed.append(key)
        print(f"{name}: {len(reference) - len(failed)} of {len(reference)} arrays equal; "
              f"differ: {failed}")  # fmt: skip
        ok = ok and not failed and not missing
    return ok


if __name__ == "__main__":
    try:
        success = main(sys.argv[1:] or DEFAULT)
        success = COMM.bcast(success, root=0)
    except Exception:
        import traceback

        traceback.print_exc()
        sys.stderr.flush()
        COMM.Abort(1)
    sys.exit(0 if success else 1)
