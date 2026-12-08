"""Compatibility entry point: `python train.py` runs the v2 benchmark.

The original single-run script is preserved as `legacy_train.py` (its outputs are
the historical `reports/evidence.json` and `models/student_performance.keras`).

    python train.py                          # full profile (30-60 min CPU)
    python train.py --config configs/smoke.yaml
    python train.py --profile smoke --skip-evaluation
"""
from __future__ import annotations

import sys

from student_performance.cli import main


def _translate(argv: list[str]) -> list[str]:
    args = list(argv)
    if args and args[0] == "--profile":
        profile = args[1]
        args = [f"--config", f"configs/{profile}.yaml", *args[2:]]
    elif args and args[0].startswith("--profile="):
        profile = args[0].split("=", 1)[1]
        args = ["--config", f"configs/{profile}.yaml", *args[1:]]
    return ["benchmark", *args]


if __name__ == "__main__":
    raise SystemExit(main(_translate(sys.argv[1:])))
