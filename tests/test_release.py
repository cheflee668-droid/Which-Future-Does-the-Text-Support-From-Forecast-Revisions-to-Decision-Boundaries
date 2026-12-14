import json
from pathlib import Path

import numpy as np
import pytest

from decisionjev.cli import main, verify_files
from decisionjev.experiment import evaluate_inventory, load, wit
from decisionjev.local import inputs, save
from decisionjev.prompts import plan_questions

ROOT = Path(__file__).resolve().parents[1]


def test_manifest_and_cli_refuse_overwrite(tmp_path):
    output = tmp_path / "check.json"
    args = ["--root", str(ROOT), "verify", "--output", str(output)]
    main(args)
    manifest = json.loads((ROOT / "data/manifest.json").read_text(encoding="utf8"))
    assert json.loads(output.read_text())["checked"] == len(manifest["files"])
    assert {"results/policy/predictions.npz", "results/temporal/dates_all.npz"} <= set(
        manifest["files"]
    )
    with pytest.raises(SystemExit):
        main(args)


def test_hash_failure_is_detected(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps({"files": {"data/x": {"sha256": "incorrect"}}}))
    (d / "x").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        verify_files(tmp_path)


def test_model_io(tmp_path):
    prompts, meta = inputs(ROOT, "test")
    data = load(ROOT / "data/inputs/test.npz")
    assert len(prompts) == 1280
    assert prompts[:2] == list(plan_questions(data["notices"][0]))
    np.testing.assert_array_equal(meta["ids"], data["ids"])
    path = tmp_path / "new.npz"
    save(path, meta)
    with pytest.raises(FileExistsError):
        save(path, meta)


def test_paper_results():
    stats = load(ROOT / "results/statistics.npz")
    forecast = wit(ROOT, stats)
    score = forecast["Qwen3.5-9B"]["economy"]["mse"]
    assert 100 * (1 - score / forecast["Sundial"]["economy"]["mse"]) == pytest.approx(41.45843)
    inventory = evaluate_inventory(ROOT, stats)
    test = inventory["test-bolt"]["Qwen3.5-9B"]
    assert test["solved"] == 292
    assert test["eligible"] == 64 and test["distinct"] == 49
    assert inventory["rewrites-bolt"]["Qwen3.5-9B"]["solved"] == 215
    assert test["regret"] == pytest.approx(4.23857, abs=1e-5)
