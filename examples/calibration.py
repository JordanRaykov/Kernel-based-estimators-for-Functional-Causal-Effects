"""Figure S5. Global and local DR-GATE compared with radial KRR."""

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from benchmarks.calibration_kernel import run_kernel_calibration_replication
from benchmarks.common_plot import calibration_figure
from benchmarks.run import run_kurisu_calibration_replication
from benchmarks.run_continuous import write_rows

ROOT = Path(__file__).resolve().parents[1]


def simulate(quick):
    sizes = [100] if quick else [100, 300, 1000]
    reps = 2 if quick else 50
    seeds = iter(np.random.SeedSequence(20260819).spawn(len(sizes) * reps))
    for n in sizes:
        for rep in range(reps):
            # Reuse the same draw under both outcome models and all estimators.
            seed = int(next(seeds).generate_state(1)[0])
            for nuisance in ("affine", "nonlinear"):
                args = dict(n=n, replication=rep, seed=seed, n_timepoints=61,
                            amplitude_nuisance=nuisance)
                yield from run_kurisu_calibration_replication(**args)
                yield from run_kernel_calibration_replication(**args)
            print(f"n={n}, replication {rep+1}/{reps}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Two paired replications at n=100")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args(argv)
    out = args.output_dir or ROOT / "results" / (
        "calibration_quick" if args.quick else "calibration"
    )
    out.mkdir(parents=True, exist_ok=True)
    result = out / "binary_calibration_kernel_results.csv"
    if not args.plot_only:
        with threadpool_limits(limits=1):
            write_rows(result, simulate(args.quick))
    calibration_figure(pd.read_csv(result), out / "figs", args.quick)
    print(f"Figure S5 written to {out / 'figs'}")


if __name__ == "__main__":
    main()
