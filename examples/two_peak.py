"""Figures 2 and 3 and Table S4. Cross-validated two-peak experiments."""

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(scenario):
    args = ['--scenario', scenario, *sys.argv[1:]]
    if 'ipykernel' in sys.modules:
        # Give spawned workers an importable main module in Spyder.
        subprocess.run([sys.executable, '-m', 'benchmarks.run_two_peak', *args], cwd=ROOT, check=True)
    else:
        sys.path.insert(0, str(ROOT))
        from benchmarks.run_two_peak import main

        main(args)


if __name__ == '__main__':
    run('extended')
