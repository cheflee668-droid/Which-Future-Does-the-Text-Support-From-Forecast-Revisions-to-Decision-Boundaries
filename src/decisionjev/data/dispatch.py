"""Held-out demand generator with a second record grammar."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

from .notices import HISTORY_LEN, HORIZON, KINDS
from .process import EventSpec, event_effect_multiplier
from .schema import Example

SEED = 23707
N_PAIRS = 128
FRAMES = (
    "Handover: planning had opened {no}. Legal rejected it. After sign-off, dispatch implemented {yes}.",
    "Both files remain in the thread. Warehouse staff booked {yes} for this shift and kept {no} as a draft.",
    "The forecast desk should carry through {yes}. It can disregard {no}, even though purchasing saw it first.",
    "The supervisor withdrew authorization for {no} and cleared {yes} to reach the floor.",
)
PARAPHRASES = (
    "Dispatch put {yes} into effect after approval. The plan originally opened under {no} is void.",
    "The draft under {no} stays in the thread. The warehouse is working to the booking under {yes}.",
    "Purchasing's earlier copy under {no} was only a proposal. Use the forecast instruction marked {yes}.",
    "Run the shift according to {yes}, as cleared by the supervisor. The authorization for {no} has lapsed.",
)
NAMES = (("birch", "hemlock"), ("indigo", "topaz"), ("sierra", "mesa"), ("linen", "silk"))


def demand(rng):
    # Two activity shifts with a day-of-week multiplier and heteroskedastic count noise.
    t = np.arange(HISTORY_LEN + HORIZON)
    clock = (t + rng.integers(24)) % 24
    level = rng.uniform(50, 105)
    week = rng.uniform(0.80, 1.16, 7)
    activity = (
        1 + 0.34 * np.exp(-(((clock - 9) / 2.5) ** 2)) + 0.46 * np.exp(-(((clock - 17) / 4) ** 2))
    )
    intensity = level * activity * week[(t // 24) % 7]
    observed = np.maximum(2, rng.poisson(intensity)).astype(float)
    expected = intensity[HISTORY_LEN:]
    return observed[:HISTORY_LEN], observed[HISTORY_LEN:], expected


def revisions(kind, rng):
    begin = int(rng.choice([1, 3, 8, 10, 14, 17, 20]))
    duration = min(int(rng.integers(3, 7)), HORIZON - begin)
    direction = int(rng.choice((-1, 1)))
    magnitude = float(rng.choice((0.15, 0.30, 0.40)))
    toss = rng.random()

    def make(start, length, amount, probability):
        return EventSpec(
            "level_shift",
            direction * amount,
            start,
            start + length - 1,
            probability,
            toss < probability,
            kind,
        )

    a = make(begin, duration, magnitude, 1)
    if kind == "cancellation":
        return a, make(begin, duration, 0, 0)
    if kind == "timing":
        alt = begin + 3 if begin < 15 else begin - 3
        return a, make(alt, min(duration, HORIZON - alt), magnitude, 1)
    if kind == "magnitude":
        return make(begin, duration, 0.10, 1), make(begin, duration, 0.30, 1)
    return make(begin, duration, magnitude, 0.85), make(begin, duration, magnitude, 0.15)


def render(name, spec):
    if spec.probability == 0:
        return f"[{name}] Carry on at the usual demand level."
    direction = "higher" if spec.signed_mag > 0 else "lower"
    return (
        f"[{name}] For hours {spec.start_h} to {spec.end_h} inclusive, plan for demand "
        f"{round(abs(spec.signed_mag) * 100)}% {direction} than usual with odds of "
        f"{round(spec.probability * 100)} in 100."
    )


def build():
    rng = np.random.default_rng(SEED)
    panel, para = [], []
    for i in range(N_PAIRS):
        x, y, expected = demand(rng)
        kind = KINDS[i % len(KINDS)]
        specs = revisions(kind, rng)
        names = NAMES[int(rng.integers(len(NAMES)))]
        order, arms = rng.permutation(2), rng.permutation(2)
        docs = " ".join(render(names[j], specs[j]) for j in order)
        frame = int(rng.integers(len(FRAMES)))
        group = f"dispatch_{i:04d}"
        changes = [
            spec.probability * (event_effect_multiplier(spec, HORIZON, True) - 1) for spec in specs
        ]
        contrast = changes[arms[0]] - changes[arms[1]]
        for role, arm in zip(("a", "b"), arms, strict=True):
            spec = specs[arm]
            for collection, templates, label in (
                (panel, FRAMES, "original"),
                (para, PARAPHRASES, "paraphrase"),
            ):
                disposition = templates[frame].format(yes=names[arm], no=names[1 - arm])
                context = f"{docs} {disposition}" if i % 2 else f"{disposition} {docs}"
                collection.append(
                    Example(
                        id=f"{group}_{role}",
                        dataset="synthetic",
                        group_id=group,
                        split="test",
                        origin_ts="2048-01-01T00:00:00+00:00",
                        context_available_ts="2047-12-31T23:00:00+00:00",
                        history=x[:, None],
                        context_text=context,
                        target=np.maximum(2, y * event_effect_multiplier(spec, HORIZON))[:, None],
                        task_constraints={"non_negative": True},
                        scale_metadata={
                            "unit": "demand_units",
                            "horizon": HORIZON,
                            "history_len": HISTORY_LEN,
                        },
                        extra={
                            "pair_role": role,
                            "phenomenon": kind,
                            "template_family": f"dispatch-{label}",
                            "event_type": spec.event_type,
                            "event_start": spec.start_h,
                            "event_end": spec.end_h,
                            "signed_mag": spec.signed_mag,
                            "stated_probability": spec.probability,
                            "oracle_operative_record": names[arm],
                            "disposition": disposition,
                            "oracle_mean": (expected * (1 + changes[arm])).tolist(),
                            "oracle_contrast": contrast.tolist(),
                            "realized_event": spec.realized,
                        },
                    )
                )
        for rows in (panel, para):
            bags = [Counter(re.findall(r"\w+", e.context_text.lower())) for e in rows[-2:]]
            if bags[0] != bags[1] or not np.any(contrast):
                raise ValueError(f"Invalid minimal pair {group}")
    return panel, para
