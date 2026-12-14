"""Reproduce Figure 1 with the two original Comet/Orbit notices."""

from pathlib import Path

import numpy as np

from decisionjev.forecast import weights
from decisionjev.inventory import Policy, orders
from decisionjev.records import choices

root = Path(__file__).resolve().parents[1]
with np.load(root / "data/inputs/test.npz", allow_pickle=False) as cases:
    notices = cases["notices"][:2]
    paths = cases["bolt"][:1]
    means = cases["oracle_mean"][:2]
with np.load(root / "data/features/test-9B.npz", allow_pickle=False) as outputs:
    p = weights(outputs["logits"][:2])
policy = Policy()
base, lines = policy.candidates(notices[:1], paths)
for text, probs in zip(notices, p, strict=True):
    active = choices(text)[int(probs.argmax())]
    q = policy.grid[orders(lines, probs[0])[0]]
    print(text)
    print(f"Qwen3.5-9B prefers {active}. Order {q:,} units.\n")
print(f"Difference in expected demand: {abs((means[0] - means[1]).sum()):.1f} units.")
for u in (0, 1):
    print(f"First-plan weight {u}: order {policy.grid[orders(lines, u)[0]]:,} units.")
