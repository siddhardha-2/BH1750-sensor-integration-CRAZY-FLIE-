#!/usr/bin/env python3
"""Run the reproducible FTC experiment and generate plots."""

import argparse
from pathlib import Path
import sys

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from mecanum_ftc.simulation import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config/simulation.yaml")
    parser.add_argument("--duration", type=float)
    parser.add_argument("--dt", type=float)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results")
    args = parser.parse_args()

    with args.config.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    duration = args.duration if args.duration is not None else config["trajectory"]["duration_s"]
    dt = args.dt if args.dt is not None else config["trajectory"]["sample_period_s"]
    run_experiment(config, args.output, duration, dt)
    print(f"Results and plots written to {args.output.resolve()}")


if __name__ == "__main__":
    main()
