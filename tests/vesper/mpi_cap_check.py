# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Checks that a VESPER ladder with the bias cap, distributed over MPI ranks, equals the local run.

Run with ``mpirun -n <ranks> python mpi_cap_check.py``. Every rank runs the ladder locally and
distributed over the ranks on the fake system of the harness, with the bias cap and the exchange
on the current configurations. Rank 0 gathers the arrays of the distributed run and compares each
of them, and the final states of all replicas (which include ``g_ref``), bitwise with the local
run. The exit code is nonzero on failure.
"""

import copy
import os
import sys

import numpy
from mpi4py import MPI

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import golden_configs  # noqa: E402
import harness  # noqa: E402

COMM = MPI.COMM_WORLD
CAP = 0.02


def config():
    cfg = copy.deepcopy(golden_configs.CONFIGS["chignolin_lre"])
    cfg["kwargs"].update(gradient_clip_kT=None, bias_cap_kT=CAP, re_acceptance="current")
    return cfg


def run(comm):
    cfg = config()
    package = __import__("pysages.methods.vesper", fromlist=["replicas"])
    method = harness.build_method(package.replicas, cfg)
    out = harness.run_multi(method, cfg, comm=comm)
    return method, out


def main():
    _, local = run(None)
    method, out = run(COMM)
    result = out.pop("__result__")
    local_result = local.pop("__result__")
    mine = harness._key_data(method.key), numpy.asarray(method.initial_params)
    for key, params in COMM.allgather(mine)[1:]:
        assert numpy.array_equal(key, mine[0]), "method key differs between ranks"
        assert numpy.array_equal(params, mine[1]), "initial_params differ between ranks"
    merged = {}
    for part in reversed(COMM.gather(out, root=0) or []):  # rank 0 last: its shared arrays win
        merged.update(part)
    states_equal = harness._tree_bytes(result.states) == harness._tree_bytes(local_result.states)
    refs = {float(state.g_ref) for state in result.states}
    states_equal = COMM.allgather(states_equal and len(refs) == 1)
    if COMM.Get_rank() != 0:
        return True
    missing = sorted(set(local) ^ set(merged))
    failed = [
        k
        for k in sorted(local)
        if k in merged and not harness.compare_arrays(local[k], merged[k])[0]
    ]
    print(f"cap ladder on {COMM.Get_size()} ranks: {len(local) - len(failed)} of {len(local)} "
          f"arrays equal to the local run; differ: {failed}; names differ: {missing}; "
          f"final states (with g_ref) equal on all ranks: {all(states_equal)}")  # fmt: skip
    return not failed and not missing and all(states_equal)


if __name__ == "__main__":
    try:
        success = COMM.bcast(main(), root=0)
    except Exception:
        import traceback

        traceback.print_exc()
        sys.stderr.flush()
        COMM.Abort(1)
    sys.exit(0 if success else 1)
