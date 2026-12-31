"""Run the continuous-treatment comparison with 100 paired replications."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import numpy as np

if __package__ in {None, ""}:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "benchmarks"

from .continuous_dr import DEFAULT_BANDWIDTHS
from .run import RESULT_FIELDS, run_continuous_replication

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPOSITORY_ROOT / "results" / "continuous_bandwidth_results.csv"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replications", type=int, default=100)
    p.add_argument("--sample-sizes", type=int, nargs="+", default=[50, 100, 250])
    p.add_argument("--output-regimes", nargs="+", choices=("rough_measurement", "smooth_process"),
                   default=["rough_measurement", "smooth_process"])
    p.add_argument("--timepoints", type=int, default=61)
    p.add_argument("--seed", type=int, default=20260819)
    p.add_argument("--overlap-mixture", type=float, default=.2,
                   help="Uniform dose mixture mass; 0 gives the original logit-normal assignment without clipping.")
    p.add_argument("--signal-detail", type=float, default=0.,
                   help="Optional amplitude of sin(2 pi dose) sin(8 pi time) in the true surface.")
    p.add_argument("--dr-folds", type=int, default=5)
    p.add_argument("--density-floor", type=float, default=.01)
    p.add_argument("--density-model", choices=("conditional", "marginal"), default="conditional")
    p.add_argument("--outcome-model", choices=("krr", "linear_dose"), default="krr")
    p.add_argument("--dose-bandwidths", type=float, nargs="+", default=list(DEFAULT_BANDWIDTHS))
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--quick", action="store_true", help="One replication at the first sample size, reduced KRR tuning.")
    args = p.parse_args(argv)
    if args.replications < 1 or min(args.sample_sizes) < max(20, 4 * args.dr_folds):
        p.error("Positive replications and at least max(20, 4*dr-folds) participants are required.")
    if not 2 <= args.dr_folds or not 0 <= args.overlap_mixture < 1:
        p.error("Use at least two folds and an overlap mixture in [0,1).")
    if (args.timepoints < 25 or args.density_floor <= 0 or min(args.dose_bandwidths) <= 0
            or not np.isfinite([args.density_floor, *args.dose_bandwidths]).all()):
        p.error("Use at least 25 timepoints and positive density floor/bandwidths.")
    if args.seed < 0 or not np.isfinite(args.signal_detail):
        p.error("The seed must be nonnegative and signal detail must be finite.")
    args.sample_sizes = list(dict.fromkeys(args.sample_sizes))
    args.output_regimes = list(dict.fromkeys(args.output_regimes))
    if args.quick:
        args.replications = 1
        args.sample_sizes = args.sample_sizes[:1]
        if args.output == DEFAULT_OUTPUT:
            args.output = DEFAULT_OUTPUT.with_name("continuous_bandwidth_quick.csv")
    return args


def source_hashes():
    return {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
            for name in ("run_continuous.py", "run.py", "dgp.py", "continuous_dr.py", "curve_fits.py", "estimators.py", "metrics.py", "geometry.py")}


def write_rows(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def main(argv=None):
    args = parse_args(argv)
    from threadpoolctl import threadpool_limits
    checkpoints = args.output.with_suffix(".checkpoints")
    meta_path = args.output.with_suffix(".json")
    configuration = {k: v for k, v in vars(args).items() if k not in {"output"}}
    identity = {"configuration": configuration, "source_hashes": source_hashes(),
                "selection": "method_specific_fixed_nuisance_loo"}
    if meta_path.exists():
        previous = json.loads(meta_path.read_text())
        if previous["identity"] != identity:
            raise ValueError("This output belongs to a different configuration or code version. Choose a new --output path.")
    elif args.output.exists() or checkpoints.exists():
        raise ValueError("Existing output/checkpoints have no matching manifest. Choose a new --output path.")
    checkpoints.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps({"identity": identity, "status": "running"}, indent=2))
    paths = []
    # Single-threaded BLAS avoids oversubscription for these small dense fits.
    with threadpool_limits(limits=1):
        for n in args.sample_sizes:
            for replication in range(args.replications):
                seed = int(np.random.SeedSequence([args.seed, n, replication]).generate_state(1)[0])
                for regime in args.output_regimes:
                    path = checkpoints / f"n{n}_r{replication:04d}_{regime}.csv"
                    paths.append(path)
                    if path.exists():
                        print(f"Resuming: retained n={n}, replication={replication}, {regime}", flush=True)
                        continue
                    print(f"Running n={n}, replication={replication+1}/{args.replications}, {regime}", flush=True)
                    rows = run_continuous_replication(
                        n=n, replication=replication, seed=seed, n_timepoints=args.timepoints,
                        output_regime=regime, quick=args.quick, overlap_mixture=args.overlap_mixture,
                        signal_detail=args.signal_detail, include_dr=True, dr_folds=args.dr_folds,
                        dr_density_floor=args.density_floor, dr_density_model=args.density_model,
                        dr_outcome_model=args.outcome_model, dr_bandwidth_grid=tuple(args.dose_bandwidths),
                    )
                    if not all(np.isfinite(row["value"]) for row in rows):
                        raise FloatingPointError("Nonfinite results; the incomplete cell was not checkpointed.")
                    write_rows(path, rows)
    count = 0
    temporary = args.output.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        for path in paths:
            with path.open(newline="", encoding="utf-8") as cell:
                for row in csv.DictReader(cell):
                    writer.writerow(row)
                    count += 1
    os.replace(temporary, args.output)
    meta_path.write_text(json.dumps({"identity": identity, "status": "complete", "n_rows": count,
                                     "completed_cells": len(paths)}, indent=2))
    print(f"Wrote {count} rows to {args.output}", flush=True)


if __name__ == "__main__":
    main()
