"""Figure S6. Radial calibration under increasing phase variation."""

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from threadpoolctl import threadpool_limits

from benchmarks.run import run_binary_study
from benchmarks.common_plot import registration_figure

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick", action="store_true", help="One replication at n=40 with reduced tuning"
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args(argv)
    out = args.output_dir or ROOT / "results" / (
        "registration_quick" if args.quick else "registration"
    )
    out.mkdir(parents=True, exist_ok=True)
    results = out / "binary_phase_kurisu_results.csv"
    if not args.plot_only:
        with threadpool_limits(limits=1):
            run_binary_study(results, [300], 10, experiment="phase", quick=args.quick)
    registration_figure(pd.read_csv(results), out / "figs", args.quick)
    print(f"Figure S6 written to {out / 'figs'}")


if __name__ == "__main__":
    main()
