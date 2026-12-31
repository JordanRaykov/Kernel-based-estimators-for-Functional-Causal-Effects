"""Figure 1. Binary treatment and common-time functional outcomes."""

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from threadpoolctl import threadpool_limits
from benchmarks.run import run_binary_study
from benchmarks.common_plot import binary_figures

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Smoke test with two paired replications per sample size.",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--plot-only", action="store_true", help="Use existing CSV files and their JSON manifests."
    )
    parser.add_argument(
        "--source",
        nargs=2,
        type=Path,
        metavar=("BASE", "N500"),
        help="Use the two original CSV files in place with --plot-only.",
    )
    args = parser.parse_args(argv)
    if args.source and not args.plot_only:
        parser.error("Use --source with --plot-only.")
    output = args.output_dir or ROOT / "results" / (
        "binary_common_quick" if args.quick else "binary_common"
    )
    output.mkdir(parents=True, exist_ok=True)
    paths = args.source or [
        output / "binary_common_extended_results.csv",
        output / "binary_common_n500_results.csv",
    ]
    reps = 2 if args.quick else 100
    frames = []
    # n=500 was added in a separate run. Each run starts its own seed sequence.
    for path, sizes in zip(paths, [(50, 100, 250), (500,)]):
        if not args.plot_only:
            with threadpool_limits(limits=1):
                run_binary_study(path, sizes, reps)
        manifest = json.loads(path.with_suffix(".json").read_text())
        config = manifest["arguments"]
        data = pd.read_csv(path)
        if (
            config["sample_sizes"] != list(sizes)
            or config["replications"] != reps
            or config["quick"]
            or config["seed"] != 20260819
            or config["timepoints"] != 61
            or len(data) != manifest["n_rows"]
        ):
            raise ValueError(f"Unexpected binary run configuration or incomplete CSV: {path}")
        frames.append(data)
    data = pd.concat(frames, ignore_index=True)
    binary_figures(data, output, reps)
    print(f"Figures 1, S1 and mean errors written to {output}")


if __name__ == "__main__":
    main()
