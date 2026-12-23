"""Run generalized MLP benchmark without touching legacy V1-V4.1 MLP results."""

import argparse
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from benchmarks.benchmark_runner import run_workload_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Run generalized MLP benchmark.")
    parser.add_argument("--output-root", type=Path, default=None, help="Override output root directory.")
    parser.add_argument("--raw-dir", type=Path, default=None, help="Optional directory to mirror raw trial CSV.")
    parser.add_argument("--allow-overwrite", action="store_true", help="Allow overwriting results from another GPU.")
    args = parser.parse_args()
    run_workload_benchmark(
        "mlp",
        output_root=args.output_root,
        raw_dir=args.raw_dir,
        allow_overwrite=args.allow_overwrite,
    )


if __name__ == "__main__":
    main()
