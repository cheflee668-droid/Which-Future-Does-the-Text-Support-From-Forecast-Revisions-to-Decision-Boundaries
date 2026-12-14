"""Replay the original random streams and compare them with the model inputs."""

from pathlib import Path

import numpy as np

from ..records import choices
from . import dispatch, notices, rewrites


def regenerate(root: Path):
    seen = set()
    counts = {}
    for split in ("train", "dev", "test", "dispatch"):
        cases = dispatch.build()[0] if split == "dispatch" else notices.build(split)
        with np.load(root / "data/inputs" / (split + ".npz"), allow_pickle=False) as data:
            np.testing.assert_array_equal([e.id for e in cases], data["ids"])
            np.testing.assert_array_equal([e.context_text for e in cases], data["notices"])
            labels = [
                choices(e.context_text).index(e.extra["oracle_operative_record"]) for e in cases
            ]
            np.testing.assert_array_equal(labels, data["truth"])
            histories = np.stack([e.history[:, 0] for e in cases[::2]])
            np.testing.assert_allclose(histories, data["history"], rtol=1e-12, atol=1e-12)
            groups = {tuple(row) for row in data["history"]}
            if len(groups) != len(cases) // 2 or groups & seen:
                raise ValueError("A history was duplicated across pairs or splits")
            seen.update(groups)
            if "target" in data:
                np.testing.assert_allclose(
                    [e.target[:, 0] for e in cases], data["target"], atol=1e-10
                )
                np.testing.assert_allclose(
                    [e.extra["oracle_mean"] for e in cases], data["oracle_mean"], atol=1e-10
                )
        counts[split] = len(cases) // 2
        if split == "test":
            changed = rewrites.rewrite([vars(e) for e in cases])
            with np.load(root / "data/inputs/rewrites.npz", allow_pickle=False) as data:
                for name, field in (
                    ("ids", "id"),
                    ("notices", "context_text"),
                    ("family", "family"),
                ):
                    np.testing.assert_array_equal([e[field] for e in changed], data[name])
                np.testing.assert_array_equal(
                    [rewrites.grammar(e["context_text"]) for e in changed], labels
                )
            counts["rewrites"] = len(changed) // 2
    return counts
