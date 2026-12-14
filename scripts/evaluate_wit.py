"""Recompute factual errors and official WIT metrics using a local benchmark."""

import argparse
import json
from pathlib import Path

from decisionjev.wit import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wit-dir", type=Path, required=True, help="Trusted pinned WhatIfTSF checkout"
    )
    parser.add_argument(
        "--ablations", action="store_true", help="Include all Qwen forecast variants"
    )
    parser.add_argument(
        "--reader-file", type=Path, help="Use new logits instead of checking archived scores"
    )
    parser.add_argument("--baseline-file", type=Path, help="New Sundial WIT predictions")
    args = parser.parse_args()
    result = run(
        Path(__file__).resolve().parents[1],
        args.wit_dir,
        args.ablations,
        args.reader_file,
        args.baseline_file,
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
