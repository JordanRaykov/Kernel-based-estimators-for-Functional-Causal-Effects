"""Fit the three Parkinson@Home comparisons and produce both paper figures."""

from pathlib import Path
import argparse
import sys

import matplotlib

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.parkinsons_figures import build_figures
from benchmarks.run_parkinsons import DEFAULT_OUTPUT_ROOT, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--plots-only", "--plot-only", action="store_true", help="Reuse saved fits in --output-dir."
    )
    args = parser.parse_args()
    if not args.plots_only:
        run(args.output_dir)
    build_figures(args.output_dir)
    print(f"Wrote the Parkinson@Home figures to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
