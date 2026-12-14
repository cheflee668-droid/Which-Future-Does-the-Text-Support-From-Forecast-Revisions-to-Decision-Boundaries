"""Cross-check the new reader with the project scorer in its WIT environment."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

root = Path(__file__).resolve().parent
cli = argparse.ArgumentParser()
cli.add_argument("--release", type=Path, required=True)
cli.add_argument("--wit", type=Path, required=True)
cli.add_argument("--write", action="store_true")
args = cli.parse_args()
release = args.release.resolve()
with (
    np.load(root / "qwen.npz", allow_pickle=False) as r,
    np.load(release / "data/inputs/wit.npz", allow_pickle=False) as data,
):
    keys = data["text_keys"]
    loc = {key: i for i, key in enumerate(r["keys"])}
    assert len(keys) == 220
    idx = [loc["wit/" + s] for s in keys]
    with TemporaryDirectory() as directory:
        path = Path(directory) / "wit_override.npz"
        np.savez(path, model="Qwen2.5-7B", text_keys=keys, logits=r["logits"][idx])
        command = [
            sys.executable,
            "scripts/evaluate_wit.py",
            "--wit-dir",
            str(args.wit.resolve()),
            "--reader-file",
            str(path),
        ]
        scores = json.loads(subprocess.check_output(command, cwd=release, text=True))
file = root / "benchmark_scores.json"
if args.write:
    file.write_text(
        json.dumps(scores, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
    )
before = json.loads(file.read_text(encoding="utf8"))
with np.load(root / "numeric.npz", allow_pickle=False) as z:
    for key, name in [("wit_base", "Sundial"), ("wit_reader", "Qwen2.5-7B-full")]:
        for metric, v in before[name].items():
            np.testing.assert_allclose(scores[name][metric], v, atol=1.0e-9, rtol=1.0e-9)
        error = z[key].reshape(3, 3, 38, 2).mean(2)
        np.testing.assert_allclose(error, scores[name]["factual_mse_mae"], rtol=1.0e-9, atol=1.0e-9)
print("PASS independent benchmark, 220 report keys, 114 factual windows, all WIT scenario metrics.")
