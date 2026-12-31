"""Figure 4. Continuous treatment with method-specific DR bandwidths."""

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from benchmarks.common_plot import continuous_figure
from benchmarks.run_continuous import main as run_continuous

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
        "--plot-only",
        action="store_true",
        help="Plot completed bandwidth results without any refits.",
    )
    parser.add_argument(
        "--source", type=Path, help="Use an existing final CSV in place with --plot-only."
    )
    args = parser.parse_args(argv)
    if args.source and not args.plot_only:
        parser.error("Use --source with --plot-only.")
    output = args.output_dir or ROOT / "results" / (
        "continuous_quick" if args.quick else "continuous"
    )
    output.mkdir(parents=True, exist_ok=True)
    final = args.source or output / "continuous_bandwidth_results.csv"
    reps = 2 if args.quick else 100
    if not args.plot_only:
        run_continuous(["--replications", str(reps), "--output", str(final)])
    manifest = json.loads(final.with_suffix(".json").read_text())
    identity = manifest["identity"]
    config = identity.get("configuration", identity)
    data = pd.read_csv(final)
    if (
        manifest["status"] != "complete"
        or manifest["n_rows"] != len(data)
        or manifest["completed_cells"] != 6 * reps
        or identity["selection"] != "method_specific_fixed_nuisance_loo"
        or config["replications"] != reps
        or config["sample_sizes"] != [50, 100, 250]
        or not manifest.get("legacy_replay_verified", True)
    ):
        raise ValueError("Expected completed runs with method-specific bandwidth selection.")
    continuous_figure(data, output, reps)
    print(f"Figure 4 (also S2) and mean surface errors written to {output}")


if __name__ == "__main__":
    main()
