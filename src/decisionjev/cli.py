"""Portable command line entry point for the paper experiments."""

import argparse
import hashlib
import json
import os
from pathlib import Path


def verify_files(root):
    manifest = json.loads((root / "data/manifest.json").read_text(encoding="utf-8"))
    for file, info in manifest["files"].items():
        path = root / file
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != info["sha256"]:
                raise ValueError(f"Data checksum mismatch: {file}")
    return len(manifest["files"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Repository root, defaults to the current directory",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, description in (
        ("verify", "Check SHA-256 digests for the offline data"),
        ("replay", "Recompute WIT and inventory results with frozen reader outputs"),
        ("refit", "Fit both readouts on 480 pairs and select on 96 validation pairs"),
        ("regenerate", "Rebuild synthetic examples and check split integrity"),
    ):
        p = sub.add_parser(name, help=description)
        p.add_argument("--output", type=Path, help="Write a new JSON file, refusing to overwrite")
        if name in ("refit", "replay"):
            p.add_argument(
                "--rule", choices=["full", "half"], default="full",
                help="Use the stated event probability (default) or half of it",
            )
        if name == "refit":
            p.add_argument(
                "--feature-dir",
                type=Path,
                help="New SPLIT-MODEL.npz reader features for all splits",
            )
            p.add_argument(
                "--paths-dir", type=Path, help="New SPLIT.npz Chronos-Bolt paths for all histories"
            )
            p.add_argument("--model", choices=["2B", "9B", "both"], default="both")
    args = parser.parse_args(argv)
    if not (args.root / "data/manifest.json").is_file():
        parser.error("Run from the DecisionJev checkout, or supply --root PATH before the command")
    if args.output and args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    # Avoid oversubscription on the small dense systems in the Newton solver.
    if args.command == "refit":
        for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
            os.environ.setdefault(var, "1")
    count = verify_files(args.root)
    if args.command == "verify":
        result = {"checked": count}
    elif args.command == "regenerate":
        from .data.regenerate import regenerate

        result = regenerate(args.root)
    else:
        from .experiment import evaluate_inventory, load, refit, wit

        stats = load(args.root / "results/statistics.npz")
        if args.command == "replay":
            result = {
                "wit": wit(args.root, stats),
                "rule": args.rule,
                "inventory": evaluate_inventory(args.root, stats, args.rule),
            }
        else:
            models = ("2B", "9B") if args.model == "both" else (args.model,)
            result = refit(args.root, models, stats, args.feature_dir, args.paths_dir, args.rule)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("x", encoding="utf-8") as f:
            f.write(text + "\n")
        print(f"Wrote {args.output}")
    else:
        print(text)


if __name__ == "__main__":
    main()
