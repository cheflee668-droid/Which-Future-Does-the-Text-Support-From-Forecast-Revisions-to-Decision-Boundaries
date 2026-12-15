"""Run the two evaluations using frozen local model outputs."""

from pathlib import Path

import numpy as np

from .forecast import effect, exchange_terms, unit_shift, weights
from .inventory import Policy, calibration_floor, orders, paired_metrics
from .records import records
from .training import Batch, fit

READERS = {"2B": "Qwen3.5-2B", "9B": "Qwen3.5-9B", "Mistral": "Mistral-7B-Instruct-v0.3"}


def load(file):
    with np.load(file, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def metrics(errors):
    """Return [seed, domain, metric] on the 38 factual windows per domain."""
    e = errors.reshape(3, 3, 38, 20)
    return np.stack([(e * e).mean((2, 3)), abs(e).mean((2, 3))], axis=-1)


def wit(root: Path, stats):
    """Replay Table 1 revisions without redistributing the benchmark text."""
    data = load(root / "data/inputs/wit.npz")
    base = data["baseline_mse"]
    h = unit_shift(data["mad"], data["median"], data["baseline"].shape[-1])
    np.testing.assert_allclose((h * h).mean(1), stats["A"])
    np.testing.assert_allclose(base.mean(0), stats["baseline"])
    result = {}
    for tag in ("sundial", *READERS):
        w = (
            np.zeros(base.shape[1])
            if tag == "sundial"
            else effect(data["logits_" + tag][data["factual_index"]])
        )
        if tag != "sundial":
            np.testing.assert_allclose(w, stats["wit-" + tag], atol=1e-12)
        mse_by_seed = (
            (base - 2 * stats["B-seed"] * w + stats["A"] * w * w).reshape(3, 3, 38).mean(2)
        )
        key = tag if tag == "sundial" else tag + "-full"
        archived = stats["runs-" + key].reshape(3, 3, 2)
        np.testing.assert_allclose(mse_by_seed, archived[:, :, 0], atol=1e-10)
        report = {}
        for j, domain in enumerate(data["domains"]):
            sl = slice(38 * j, 38 * j + 38)
            mse = mse_by_seed[:, j].mean()
            mae = archived[:, j, 1].mean()
            sm = mse_by_seed[:, j].std(ddof=1)
            sa = archived[:, j, 1].std(ddof=1)
            row = {
                "mse": float(mse),
                "mse_sd": float(sm),
                "archived_mae": float(mae),
                "archived_mae_sd": float(sa),
            }
            if tag != "sundial":
                row.update(
                    exchange_terms(
                        stats["A"][sl], stats["B"][sl], w[sl], stats[str(domain) + "-donors"]
                    )
                )
            report[str(domain)] = row
        result[READERS.get(tag, "Sundial")] = report
    return result


def panel(root: Path, split, anchor="bolt", paths_file=None, rule="full"):
    """Each adjacent pair shares a history and two candidate plans."""
    if split not in ("test", "dispatch", "dev", "train", "rewrites") or anchor not in (
        "sun",
        "bolt",
    ):
        raise ValueError("Unknown split or baseline")
    data = load(root / "data/inputs" / (("test" if split == "rewrites" else split) + ".npz"))
    if split == "rewrites":
        changed = load(root / "data/inputs/rewrites.npz")
        np.testing.assert_array_equal(data["ids"], changed["ids"])
        if any(
            records(x) != records(y)
            for x, y in zip(data["notices"], changed["notices"], strict=True)
        ):
            raise ValueError("The rewrite changed a plan record")
        data.update(changed)
    if paths_file:
        fresh = load(paths_file)
        np.testing.assert_array_equal(fresh["ids"], data["ids"])
        if fresh[anchor].shape != data[anchor].shape:
            raise ValueError("Expected a complete set of path ensembles")
        data[anchor] = fresh[anchor]
    notices = data["notices"]
    if any(records(x) != records(y) for x, y in zip(notices[::2], notices[1::2], strict=True)):
        raise ValueError("The two notices do not describe the same plans")
    policy = Policy(rule=rule)
    base, plans = policy.candidates(notices[::2], data[anchor])
    data["costs"] = np.repeat(plans, 2, axis=0)
    data["base"] = np.repeat(base, 2, axis=0)
    if "target" in data:
        data["realized"] = policy.costs(data["target"])
    return data


def reader(root, split, model, ids, source=None):
    a = load(source if source else root / "data/features" / f"{split}-{model}.npz")
    if "split" in a and str(a["split"]) != split:
        raise ValueError("Reader outputs belong to another split")
    if "model" in a and str(a["model"]) != model:
        raise ValueError("Different checkpoint supplied for this reader")
    if a["logits"].shape != (len(ids), 2, 2):
        raise ValueError("Expected two orders and two letters per notice")
    np.testing.assert_array_equal(a["ids"], ids)
    return a


def evaluate_inventory(root, stats, rule="full"):
    saved = load(root / "results/full/predictions.npz")
    result = {}
    for split, anchor in (
        ("test", "bolt"),
        ("test", "sun"),
        ("dispatch", "bolt"),
        ("dispatch", "sun"),
        ("rewrites", "bolt"),
        ("rewrites", "sun"),
    ):
        d = panel(root, split, anchor, rule=rule)
        label = split + "-" + anchor
        key = "test-" + anchor if split == "rewrites" else label
        costs, truth, realized = d["costs"], d["truth"], d["realized"]
        # The original cost archive used Half. Recover Full independently
        # from that archive using linearity of expectation.
        reference = stats[key + "-L"]
        if rule == "full":
            reference = 2 * reference - stats[key + "-base"][:, None, :]
        np.testing.assert_allclose(costs, reference, atol=1e-8)
        np.testing.assert_array_equal(truth, stats[key + "-truth"])
        np.testing.assert_allclose(
            realized - realized.min(1, keepdims=True), stats[key + "-regret"], atol=1e-8
        )
        result[label] = {}
        for model in ("2B", "9B"):
            raw = reader(root, split, model, d["ids"])["logits"]
            u = weights(raw)[:, 0]
            prefix = "rewrite" if split == "rewrites" else label
            np.testing.assert_allclose(u, stats[f"{prefix}-{model}-raw"], atol=1e-10)
            panel_name = "rewrite-" + anchor if split == "rewrites" else label
            recorded = saved[f"{panel_name}-{rule}-{model}-frozen-q"]
            np.testing.assert_array_equal(orders(costs, u), recorded)
            summary = paired_metrics(costs, u, truth, realized)
            summary["floor"] = float(
                np.mean(
                    [
                        calibration_floor(lines, p, int(y))
                        for lines, p, y in zip(costs, u, truth, strict=True)
                    ]
                )
            )
            if label == "test-bolt":
                summary["ablation_regret"] = {}
                for i, mode in enumerate(({}, {"single": True}, {"hard": True})):
                    v = weights(raw, **mode)[:, 0]
                    choices = orders(costs, v)
                    regret = (realized[np.arange(len(v)), choices] - realized.min(1)).mean()
                    if rule == "half":
                        np.testing.assert_allclose(
                            regret, stats["plan-ablation-" + model][i, 2], atol=1e-7
                        )
                    summary["ablation_regret"][("full", "single", "hard")[i]] = float(regret)
            result[label][READERS[model]] = summary
        neutral = paired_metrics(costs, np.full(len(truth), 0.5), truth, realized)
        result[label]["equal_regret"] = neutral["regret"]
        result[label]["no_text_regret"] = float(
            np.mean(realized[np.arange(len(truth)), d["base"].argmin(1)] - realized.min(1))
        )
    return result


def refit(root, models, stats, feature_dir=None, paths_dir=None, rule="full"):
    """Selection has no access to test features, plans or outcomes."""

    def get_panel(split):
        name = "test" if split == "rewrites" else split
        file = paths_dir / f"{name}.npz" if paths_dir else None
        return panel(root, split, paths_file=file, rule=rule)

    def get_reader(split, model, ids):
        file = feature_dir / f"{split}-{model}.npz" if feature_dir else None
        return reader(root, split, model, ids, file)

    train = get_panel("train")
    dev = get_panel("dev")

    def batch(data, split, model):
        outputs = get_reader(split, model, data["ids"])
        return Batch(outputs["x"], outputs["logits"], data["costs"], data["truth"])

    heads = {m: fit(batch(train, "train", m), batch(dev, "dev", m)) for m in models}
    report = {}
    saved = None if feature_dir or paths_dir else load(root / "results/full/predictions.npz")
    for split in ("test", "rewrites", "dispatch"):
        data = get_panel(split)
        label = "rewrite" if split == "rewrites" else split
        for model, fitted in heads.items():
            logs = get_reader(split, model, data["ids"])
            for name, head in fitted.items():
                u = head.predict(logs["x"], logs["logits"])
                if saved is not None:
                    method = "ce" if name == "ce" else "switch"
                    key = f"{label}-bolt-{rule}-{model}-{method}"
                    reference = np.exp(-np.logaddexp(0.0, -saved[key + "-logits"]))
                    np.testing.assert_allclose(u, reference, atol=1e-6, rtol=1e-6)
                    np.testing.assert_array_equal(orders(data["costs"], u), saved[key + "-q"])
                    if rule == "half":
                        prefix = "rewrite" if split == "rewrites" else label + "-bolt"
                        np.testing.assert_allclose(
                            u, stats[f"{prefix}-{model}-480-{name}"], atol=1e-6, rtol=1e-6
                        )
                value = paired_metrics(data["costs"], u, data["truth"], data["realized"])
                report[f"{split}/{READERS[model]}/{name}"] = dict(
                    penalty=head.penalty, validation=head.validation, **value
                )
    return report
