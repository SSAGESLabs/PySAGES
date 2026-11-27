# SPDX-License-Identifier: MIT
# See LICENSE.md and CONTRIBUTORS.md at https://github.com/SSAGESLabs/PySAGES

"""
Generate or check the VESPER golden outputs.

Usage::

    python generate_golden.py --tree-root PATH --package vesper_v46 --out DIR \\
        [--configs adp atp3 ...] [--check]

``--tree-root`` is put first on ``sys.path``. The module of ``<package>`` that defines the
multi-replica loop (``vesper`` or ``replicas``) is imported from it.
Run on CPU, for example with ``JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=``.
"""

import argparse
import hashlib
import importlib
import io
import json
import os
import platform
import re
import sys
import time
import zipfile

import numpy

HERE = os.path.dirname(os.path.abspath(__file__))
REFERENCE_PACKAGE = "vesper_v46"
REFERENCE_SOURCE_HASH = "19c2b91b022bb9a6dd23ead777b86f144cdc844b8a0c1b0560ca5f66e20f6804"


def _collation_key(path):
    letters = re.sub(r"[^0-9A-Za-z]", "", path).lower()
    return (letters, path)


def source_hash(pkg_dir):
    """Equivalent of ``cd pkg_dir; find . -name '*.py' | sort | xargs sha256sum | sha256sum``.

    ``sort`` is taken in the en_US collation, which ignores punctuation (``./__init__.py``
    sorts between ``./colvar.py`` and ``./models.py``).  The key below reproduces that order
    without depending on the locale being installed.
    """
    paths = []
    for root, _, files in os.walk(pkg_dir):
        for f in files:
            if f.endswith(".py"):
                rel = os.path.relpath(os.path.join(root, f), pkg_dir)
                paths.append("./" + rel.replace(os.sep, "/"))
    listing = ""
    for rel in sorted(paths, key=_collation_key):
        with open(os.path.join(pkg_dir, rel), "rb") as fh:
            listing += "%s  %s\n" % (hashlib.sha256(fh.read()).hexdigest(), rel)
    return hashlib.sha256(listing.encode()).hexdigest()


def serialize_npz(arrays):
    """Deterministic compressed npz bytes (fixed member timestamps and order)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name in sorted(arrays):
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            member = io.BytesIO()
            numpy.lib.format.write_array(member, numpy.ascontiguousarray(arrays[name]))
            zf.writestr(info, member.getvalue())
    return buf.getvalue()


def load_npz(path):
    with numpy.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def load_module(package):
    """Returns the module of ``package`` that defines the multi-replica loop."""
    for name in ("vesper", "replicas"):
        try:
            module = importlib.import_module(package + "." + name)
        except ModuleNotFoundError:
            continue
        if hasattr(module, "_run_local_multi"):
            return module
    # a tree whose loops run on pysages.replicas: the driver does not patch the module
    return importlib.import_module(package + ".replicas")


def run_config(module, cfg, harness):
    method = harness.build_method(module, cfg)
    if cfg["kind"] == "single":
        arrays = harness.run_single(method, cfg)
        prefixes = [""]
    else:
        if hasattr(module, "_run_local_multi"):  # the production tree has its own loops
            arrays = harness.run_local_multi(method, cfg, module)
        else:
            arrays = harness.run_multi(method, cfg)
            arrays.pop("__result__")
        prefixes = ["r%d_" % i for i in range(len(method.submethods))]
    diag = {}
    try:
        diag["clip"] = harness.clip_activity(method, cfg, arrays, prefixes)
    except Exception as exc:  # diagnostics never affect the golden record
        diag["clip"] = "unavailable: %r" % (exc,)
    return arrays, diag


def summarize(cfg, arrays):
    info = {}
    if cfg["kind"] == "single":
        info["steps"] = int(arrays["xi"].shape[0])
        info["loss_history_last"] = arrays["epoch_loss_history"][-1].tolist()
        info["loss_finite_each_epoch"] = [
            bool(numpy.isfinite(arrays["epoch_loss_history"][e][e])) for e in range(cfg["epochs"])
        ]
        snis = arrays["epoch_snis"][-1]
        info["snis_nonzero"] = bool(numpy.any(numpy.nan_to_num(snis) != 0.0))
        info["snis_finite_rows"] = int(numpy.isfinite(snis).all(axis=1).sum())
        info["fit_steps"] = arrays["epoch_fit_steps_history"][-1].tolist()
        info["max_abs_bias"] = [float(numpy.abs(arrays["bias"][i::1]).max()) for i in (0,)][0]
        info["xi_span"] = float(numpy.ptp(arrays["xi"], axis=0).max())
    else:
        n_rep = len([k for k in arrays if k.endswith("_bias")])
        info["replicas"] = n_rep
        info["steps_per_replica"] = int(arrays["r0_xi"].shape[0])
        names = [str(n) for n in arrays["epoch_stat_names"]]
        stats = arrays["epoch_stats"]
        info["loss_per_epoch"] = stats[:, names.index("loss")].tolist()
        info["loss_finite_each_epoch"] = [
            bool(v) for v in numpy.isfinite(stats[:, names.index("loss")])
        ]
        info["fit_steps"] = stats[:, names.index("fit_steps")].tolist()
        info["xi_pairs_per_epoch"] = [
            [tuple(int(v) for v in p) for p in row if p[0] >= 0] for row in arrays["epoch_xi_pairs"]
        ]
        info["si_pairs_per_epoch"] = [
            [tuple(int(v) for v in p) for p in row if p[0] >= 0] for row in arrays["epoch_si_pairs"]
        ]
        info["pw_changed_replicas_per_epoch"] = arrays["epoch_pw_changed"].sum(axis=1).tolist()
        info["snis_stat_columns_nonzero"] = bool(
            any(
                numpy.any(stats[:, i] != 0.0)
                for i, n in enumerate(names)
                if n.startswith("snis_") or n.startswith("trust_")
            )
        )
        info["xi_span"] = float(
            max(numpy.ptp(arrays["r%d_xi" % i], axis=0).max() for i in range(n_rep))
        )
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tree-root", required=True)
    ap.add_argument("--package", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--expect-source-hash", default=None)
    args = ap.parse_args(argv)

    tree_root = os.path.abspath(args.tree_root)
    sys.path.insert(0, tree_root)
    sys.path.insert(1, HERE)

    pkg_dir = os.path.join(tree_root, *args.package.split("."))
    src_hash = source_hash(pkg_dir)
    expected = args.expect_source_hash
    if expected is None and args.package == REFERENCE_PACKAGE:
        expected = REFERENCE_SOURCE_HASH
    if expected is not None and src_hash != expected:
        print("source hash mismatch: got %s, expected %s" % (src_hash, expected))
        return 2

    import golden_configs
    import harness
    import jax

    module = load_module(args.package)
    names = args.configs or list(golden_configs.CONFIGS)
    os.makedirs(args.out, exist_ok=True)
    manifest_path = os.path.join(args.out, "MANIFEST.json")

    results, ok = {}, True
    for name in names:
        cfg = golden_configs.CONFIGS[name]
        t0 = time.time()
        arrays, diag = run_config(module, cfg, harness)
        blob = serialize_npz(arrays)
        results[name] = dict(
            arrays=arrays,
            blob=blob,
            seconds=time.time() - t0,
            summary=summarize(cfg, arrays),
            diagnostics=diag,
        )
        print("%s: %d s, %d bytes" % (name, results[name]["seconds"], len(blob)), flush=True)
        print("  summary: %s" % json.dumps(results[name]["summary"]), flush=True)
        print("  diagnostics: %s" % json.dumps(diag), flush=True)

    if args.check:
        for name in names:
            path = os.path.join(args.out, name + ".npz")
            old = load_npz(path)
            new = results[name]["arrays"]
            if sorted(old) != sorted(new):
                print("%s: array names differ" % name)
                ok = False
                continue
            for key in sorted(new):
                equal, diff = harness.compare_arrays(old[key], new[key])
                ok = ok and equal
                print("%s %-28s equal=%s max_abs_diff=%.3e" % (name, key, equal, diff))
            with open(path, "rb") as fh:
                same_bytes = fh.read() == results[name]["blob"]
            print("%s: file bytes identical: %s" % (name, same_bytes))
            ok = ok and same_bytes
        print("CHECK %s" % ("PASSED" if ok else "FAILED"))
        return 0 if ok else 1

    files, manifest = {}, {}
    for name in names:
        path = os.path.join(args.out, name + ".npz")
        with open(path, "wb") as fh:
            fh.write(results[name]["blob"])
        files[name + ".npz"] = hashlib.sha256(results[name]["blob"]).hexdigest()
    if os.path.exists(manifest_path):
        with open(manifest_path) as fh:
            manifest = json.load(fh)
    manifest.update(
        jax=jax.__version__,
        jaxlib=__import__("jaxlib").__version__,
        numpy=numpy.__version__,
        python=platform.python_version(),
        platform=jax.default_backend(),
        x64=bool(jax.config.jax_enable_x64),
        configs=sorted(set(manifest.get("configs", [])) | set(names)),
        source=dict(package=args.package, combined_sha256=src_hash),
    )
    manifest.setdefault("files", {}).update(files)
    manifest["summaries"] = dict(manifest.get("summaries", {}))
    for name in names:
        manifest["summaries"][name] = dict(
            results[name]["summary"], diagnostics=results[name]["diagnostics"]
        )
    with open(manifest_path, "w") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
