"""Export each notice's plan weight, selected order and hindsight regret."""

import argparse
import csv
from pathlib import Path

import numpy as np

from decisionjev.experiment import panel, reader
from decisionjev.forecast import weights
from decisionjev.inventory import Policy, orders
from decisionjev.records import choices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["test", "rewrites", "dispatch"], default="test")
    parser.add_argument("--model", choices=["2B", "9B"], default="9B")
    parser.add_argument("--anchor", choices=["bolt", "sun"], default="bolt")
    parser.add_argument("--reader-file", type=Path, help="New reader outputs for this split")
    parser.add_argument("--paths-file", type=Path, help="New numeric forecasts")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rule", choices=["full", "half"], default="full")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new CSV file")
    root = Path(__file__).resolve().parents[1]
    data = panel(root, args.split, args.anchor, args.paths_file, args.rule)
    raw = reader(root, args.split, args.model, data["ids"], args.reader_file)
    u = weights(raw["logits"])[:, 0]
    index = orders(data["costs"], u)
    cost = data["realized"]
    regret = cost[np.arange(len(index)), index] - cost.min(1)
    grid = Policy().grid
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "notice_id",
                "plan_1",
                "plan_2",
                "weight_1",
                "authorized",
                "order",
                "realized_cost",
                "regret",
            ]
        )
        for i, text in enumerate(data["notices"]):
            plans = choices(text)
            writer.writerow(
                [
                    data["ids"][i],
                    *plans,
                    u[i],
                    plans[data["truth"][i]],
                    grid[index[i]],
                    cost[i, index[i]],
                    regret[i],
                ]
            )
    print(f"Wrote {len(index)} orders to {args.output}")


if __name__ == "__main__":
    main()
