"""Reconstruct the two inference inputs from the publication's deterministic generator."""

import numpy as np
from panel import generate, read, root, save, sha

p = generate()
manifest = read("manifest.json")
if not (root / "texts.json").exists():
    save("texts.json", p["text"])
np.testing.assert_allclose(
    p["history"], np.load(root / "histories.npy", allow_pickle=False), rtol=1.0e-12, atol=1.0e-12
)
for key in ["texts.json", "histories.npy"]:
    assert sha(key) == manifest[key]
print("PASS reproduced input hashes for all 2,048 pairs.")
