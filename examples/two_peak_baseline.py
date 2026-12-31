"""Figure S7. Two-peak comparison with two fixed KRR penalties."""

from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from two_peak import run

    run('amplitude_timing')
