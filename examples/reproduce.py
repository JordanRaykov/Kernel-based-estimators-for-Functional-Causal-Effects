"""Run the paper examples sequentially. Each standalone script is also usable in Spyder."""

import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
STUDIES = {
    "binary_common": "binary_common",
    "two_peak": "two_peak_manuscript",
    "continuous": "continuous",
    "calibration": "calibration",
    "registration": "registration",
    "two_peak_baseline": "two_peak_comparison",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick", action="store_true", help="Reduced synthetic runs, saved separately"
    )
    parser.add_argument(
        "--plot-only", action="store_true", help="Read completed study outputs"
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="Worker count for the two-peak studies"
    )
    parser.add_argument(
        "--include-wearable",
        action="store_true",
        help="Also run the full Parkinson@Home analysis, even in quick mode",
    )
    parser.add_argument("--output-root", type=Path, default=HERE.parent / "results")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    studies = dict(STUDIES)
    if args.include_wearable:
        studies["parkinsons"] = "parkinsons_updated"
    for script, folder in studies.items():
        quick = args.quick and script != "parkinsons"
        out = args.output_root.resolve() / (folder + ("_quick" if quick else ""))
        cmd = [sys.executable, str(HERE / (script + ".py")), "--output-dir", str(out)]
        if script in ("two_peak", "two_peak_baseline"):
            cmd.extend(["--workers", str(args.workers)])
        if quick:
            cmd.append("--quick")
        if args.plot_only:
            cmd.append("--plot-only")
        print(f"Running {script} in {out}", flush=True)
        subprocess.run(cmd, check=True, cwd=HERE.parent)


if __name__ == "__main__":
    main()
