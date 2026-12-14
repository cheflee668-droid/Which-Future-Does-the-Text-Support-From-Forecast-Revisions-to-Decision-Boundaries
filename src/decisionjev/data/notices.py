"""Paired notices. The training stream includes the 480-pair extension."""

from __future__ import annotations

import re
from collections import Counter
from datetime import UTC, datetime, timedelta

import numpy as np

from .process import (
    EventSpec,
    _sample_base_process,
    compute_oracle_distribution,
    event_effect_multiplier,
)
from .schema import Example

HORIZON = 24
HISTORY_LEN = 168
KINDS = ("cancellation", "timing", "magnitude", "probability")


def describe(name: str, event: EventSpec) -> str:
    label = f"Filed record {name}: "
    if event.probability == 0:
        return label + "the existing demand plan stays in force throughout the horizon."
    direction = "above" if event.signed_mag > 0 else "below"
    window = f"from hour {event.start_h} through hour {event.end_h}, inclusive"
    change = f"retail demand is {round(abs(event.signed_mag) * 100)}% {direction} the usual level {window}"
    if event.probability == 1:
        return label + change + "."
    chance = round(100 * event.probability)
    return label + f"there is a {chance}% chance that {change}. Otherwise keep usual demand."


def cases(kind: str, rng: np.random.Generator) -> tuple[EventSpec, EventSpec]:
    window, alternative = rng.choice([6, 12, 18], 2, replace=False).tolist()
    sign = float(rng.choice([-1, 1]))
    strength = float(rng.choice([0.25, 0.35, 0.45]))
    latent = rng.random()

    def spec(start: int, magnitude: float, probability: float) -> EventSpec:
        return EventSpec(
            "level_shift",
            sign * magnitude,
            start,
            start + 5,
            probability,
            latent < probability,
            kind,
        )

    if kind == "cancellation":
        return spec(window, strength, 1), spec(window, 0, 0)
    if kind == "timing":
        return spec(window, strength, 1), spec(alternative, strength, 1)
    if kind == "magnitude":
        return spec(window, 0.45, 1), spec(window, 0.20, 1)
    return spec(window, strength, 0.75), spec(window, strength, 0.25)


PANELS = {
    "train": (
        335177,
        480,
        (
            ("keep", "drop"),
            "Instructions: mark the {yes} entry {keep} and the {no} entry {drop}.",
            "The forecast follows {yes}; discard {no} as an outdated instruction.",
            "Apply the {yes} version. Set the {no} version aside.",
            "Released copy: {yes}. Voided copy: {no}.",
            "Of the two listed items, select {yes} for the plan and omit {no}.",
            "The {no} document is for reference. Enact the {yes} document.",
            "A correction invalidates {no} and confirms {yes}.",
            "The accepted entry is {yes}. Return {no} to the drafts folder.",
        ),
        (("atlas", "boreal"), ("slate", "brick"), ("fern", "palm"), ("delta", "omega")),
    ),
    "dev": (
        585211,
        96,
        (
            ("enact", "discard"),
            "Decision register: {no} denied, {yes} approved.",
            "Use the measures from file {yes}. File {no} failed to clear review.",
            "Authorization is granted to {yes}, with {no} withdrawn from consideration.",
            "Dispatch confirmed the instruction under {yes}; the one under {no} is inactive.",
        ),
        (("juniper", "alder"), ("cyan", "violet"), ("quartz", "mica"), ("rome", "troy")),
    ),
    "test": (
        786241,
        320,
        (
            ("retain", "dismiss"),
            "Two files went to committee. The instruction in {no} never took effect. The one in {yes} did.",
            "The approvals ledger lists {yes} under committed policy and {no} under historical alternatives.",
            "The planning team was told to honor {yes} even if {no} was the version circulated earlier.",
            "In the clerk's handover, {no} is marked rehearsal. Only the instruction from {yes} reached scheduling.",
            "The manager's ruling: {no} is ruled out for this cycle. Forecasts should incorporate the entry for {yes}.",
            "The audit found {yes} attached to the binding order; {no} was attached to a rejected memo.",
            "Cross-check with scheduling: their final sign-off is against file {yes}. They never implemented file {no}.",
            "For the forecast, read file {no} as a proposal and file {yes} as the approved demand guidance.",
        ),
        (("poppy", "larch"), ("silver", "copper"), ("comet", "orbit"), ("ridge", "basin")),
    ),
}


def panel_cases(split: str):
    seed, size, descriptions, names = PANELS[split]
    _, *frames = descriptions
    rng = np.random.default_rng(seed)
    for index in range(size):
        history, future, params = _sample_base_process(rng, HISTORY_LEN, HORIZON, split)
        specs = cases(KINDS[index % len(KINDS)], rng)
        labels = names[int(rng.integers(len(names)))]
        form = frames[int(rng.integers(len(frames)))]
        order = rng.permutation(2).tolist()
        arms = rng.permutation(2).tolist()
        yield history, future, params, specs, labels, form, order, arms


def build(split: str) -> list[Example]:
    seed, _, descriptions, _ = PANELS[split]
    (keep, drop), *_ = descriptions
    base = datetime(2040, 1, 1, tzinfo=UTC)
    rows = []
    for index, (history, future, params, specs, labels, form, order, arms) in enumerate(
        panel_cases(split)
    ):
        kind = KINDS[index % len(KINDS)]
        group = f"rv2_{split}_{index:04d}"
        origin = base + timedelta(days=seed % 5000 + index)
        documents = " ".join(describe(labels[i], specs[i]) for i in order)
        expected = [
            s.probability * (event_effect_multiplier(s, HORIZON, force_realized=True) - 1)
            for s in specs
        ]
        contrast = expected[arms[0]] - expected[arms[1]]
        pair = []
        for role, i in zip(("a", "b"), arms, strict=True):
            spec = specs[i]
            disposition = form.format(yes=labels[i], no=labels[1 - i], keep=keep, drop=drop)
            message = f"{documents} {disposition}" if index % 2 else f"{disposition} {documents}"
            oracle, se = compute_oracle_distribution(
                params,
                spec,
                HISTORY_LEN,
                HORIZON,
                n_draws=2000,
                seed=seed + index,
            )
            target = np.maximum(2.0, future * event_effect_multiplier(spec, HORIZON))
            pair.append(
                Example(
                    id=f"{group}_{role}",
                    dataset="synthetic",
                    group_id=group,
                    split=split,
                    origin_ts=origin.isoformat(),
                    history=history[:, None],
                    context_text=message,
                    context_available_ts=(origin - timedelta(hours=1)).isoformat(),
                    target=target[:, None],
                    task_constraints={"non_negative": True},
                    scale_metadata={
                        "unit": "demand_units",
                        "horizon": HORIZON,
                        "history_len": HISTORY_LEN,
                    },
                    extra={
                        "pair_role": role,
                        "phenomenon": kind,
                        "template_family": f"revision-v2-{split}",
                        "event_type": "negation" if spec.probability == 0 else spec.event_type,
                        "event_start": spec.start_h,
                        "event_end": spec.end_h,
                        "signed_mag": spec.signed_mag,
                        "stated_probability": spec.probability,
                        "realized_event": spec.realized,
                        "oracle_operative_record": labels[i],
                        "disposition": disposition,
                        "oracle_mean": oracle.tolist(),
                        "oracle_mc_se": se,
                        "oracle_contrast": contrast.tolist(),
                    },
                )
            )
        bags = [Counter(re.findall(r"\w+", e.context_text.lower())) for e in pair]
        if (
            bags[0] != bags[1]
            or not np.any(contrast)
            or pair[0].context_text == pair[1].context_text
        ):
            raise ValueError(f"Invalid lexical minimal pair {group}")
        rows.extend(pair)
    return rows
