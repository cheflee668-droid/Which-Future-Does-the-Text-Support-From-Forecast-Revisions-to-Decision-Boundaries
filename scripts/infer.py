"""Extract new local reader features or forecasts. Requires a CUDA environment."""

import argparse
from pathlib import Path

from decisionjev.local import bolt_inventory, read_local, save, sundial_wit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["2B", "9B", "Mistral", "Sundial", "Bolt"], required=True)
    p.add_argument("--checkpoint", type=Path, required=True, help="Local model directory")
    p.add_argument(
        "--split", choices=["wit", "train", "dev", "test", "rewrites", "dispatch"], required=True
    )
    p.add_argument("--wit-dir", type=Path, help="Trusted WhatIfTSF checkout")
    p.add_argument(
        "--trust-sundial-code",
        action="store_true",
        help="Execute the local Sundial checkpoint's Python model code",
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    folder = args.checkpoint.resolve()
    if not folder.is_dir() or args.output.exists():
        p.error("Supply a local model directory and a new output path")
    if args.split == "wit" and not args.wit_dir:
        p.error("WIT requires --wit-dir")
    if args.model == "Sundial":
        if args.split != "wit" or not args.trust_sundial_code:
            p.error("Sundial needs --split wit and --trust-sundial-code after code review")
        data = sundial_wit(root, folder, args.wit_dir)
    elif args.model == "Bolt":
        if args.split in {"wit", "rewrites"}:
            p.error("Use Bolt on inventory histories. Rewrites reuse test histories.")
        data = bolt_inventory(root, folder, args.split)
    else:
        data = read_local(root, folder, args.model, args.split, args.wit_dir)
    save(args.output, data)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
