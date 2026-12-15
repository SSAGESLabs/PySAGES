# VESPER on the Mueller-Brown surface (JAX MD)

One overdamped particle in the 2D Mueller-Brown potential, with its `x` and `y` coordinates as
collective variables, so the free energy that VESPER learns is the potential itself. All scripts
run on one CPU core in under 20 seconds and share `toy.py`. They need `jax-md` (`matplotlib` for
`--plot`, `mpi4py` for `--mpi`). Run them from this folder.

```bash
python muller_brown.py                   # one replica: loss and learned free energy at the minima
python muller_brown.py --plot mb.png     # also saves the exact and learned surfaces
python ladder.py                         # three levels with exchanges: acceptance per pair, G
mpirun -n 3 python ladder.py --mpi       # the same ladder with one replica per rank
python pooled_readout.py                 # pools the samples of all levels with MBAR
```

- `muller_brown.py`: a single replica. The default run (about 10 seconds) is a demonstration of the
  workflow and is not converged: the learned free energy at the two other minima is about 11 kT
  above the first, against 3.9 and 6.6 kT exactly. Longer runs or other learning rates did not
  help in the trials we made (80 epochs: 67 and 70 kT), so the defaults are left as they are.
- `ladder.py`: `K = 3` levels, `alpha = 1 / geomspace(1, 6, K)`, exchange after every epoch.
  Prints the accepted fraction of each neighbor pair (0.30 and 0.90 in the run of this README)
  and the learned `G` at the minima (0.8 and 3.8 kT against 3.9 and 6.6 kT); it is not converged
  either.
- `pooled_readout.py`: after the ladder run, pools the physical samples of the last epochs of all
  levels. Each pair (epoch, level) is a state with bias `-(1 - alpha_k) G_epoch`, whose reduced
  energies come from `level_reduced_energies`; `pysages.replicas.pool` (MBAR) weighs the samples
  to the unbiased system, and the free energy of a disc around each minimum is printed next to
  `G` and the exact value.

VESPER keeps a step counter on the host and cannot run inside a compiled JAX MD step, so the
scripts call `pysages.run(method, ..., jit_compile=False)`; this also holds for ladders. The
backend then runs the simulation step as given, so `toy.py` compiles it with `jax.jit` itself
(about nine times faster than the uncompiled step for these scripts).
