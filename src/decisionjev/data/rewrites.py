"""Fixed-name counterfactuals, cue matching and known-grammar control."""

import re
from collections import Counter

import numpy as np

from ..records import choices, records

# Both arms use the same plan mentions. Only the two words in brackets trade places.
# First bracket alternative authorizes the first mention.
TEXT = {
    "Authority": [
        "Only the manager can authorize a change. The [manager|intern] asked us to use {a}. The [intern|manager] asked us to use {b}.",
        "Two offices disagree. Sales requested {a} and Finance requested {b}. The board delegated this decision to [Sales|Finance], not [Finance|Sales].",
        "The [director|trainee] signed off on {a}. The [trainee|director] signed off on {b}. Only the director has signing rights.",
        "The order from [headquarters|marketing] says to apply {a}, while [marketing|headquarters] says to apply {b}. Only instructions from headquarters bind the store.",
    ],
    "Revision": [
        "The first memo named {b}. A correction at [noon|dawn] selected {a}. A correction at [dawn|noon] selected {b}. The latest correction prevails.",
        "Operations first chose {a}. The [final|interim] amendment calls for {a}. The [interim|final] amendment calls for {b}. Only the final amendment counts.",
        "An initial note requested {b}. The editor changed it to {a} in revision [three|two]. Revision [two|three] specifies {b}. The highest revision number governs.",
        "Use the last signed version. The draft listed {a}. At [17:00|09:00] the clerk signed {a}. At [09:00|17:00] the clerk signed {b}. Both signatures are from today.",
    ],
    "Reference": [
        "Rae proposed {a}. Jo proposed {b}. The committee accepted the proposal from [Rae|Jo] and returned the one from [Jo|Rae] for review.",
        "There are two recommendations, {a} and {b}, in that order. The [latter|former] was withdrawn. The [former|latter] remains in force.",
        "Pilar submitted {a}, and Leon submitted {b}. The board overruled [Leon|Pilar] and upheld [Pilar|Leon]. Use the proposal it upheld.",
        "The red folder contains {a}. The blue folder contains {b}. The [blue|red] folder went to the archive. The [red|blue] folder holds the authorized instructions.",
    ],
    "Scope": [
        "Prepare the forecast for this store. The directive for [this|another] store says to use {a}. The directive for [another|this] store says to use {b}.",
        "This forecast covers Monday alone. The order for [Monday|Tuesday] specifies {a}, while the one for [Tuesday|Monday] specifies {b}.",
        "We are planning the east branch. For the [east|west] branch, apply {a}. For the [west|east] branch, apply {b}.",
        "Only retail orders are in scope. The [retail|wholesale] desk chose {a}. The [wholesale|retail] desk chose {b}.",
    ],
}


def lexical(text):
    # Choose the name closest to an operative cue within the same clause.
    # Ignore the immutable numerical records and break ties by record order.
    head = text.split("Filed record")[0].lower()
    names = choices(text)
    cue = r"\b(manager|director|headquarters|final|accepted|upheld|force|authorized|this|retail|latest|apply|selected|use|signed|chose)\b"
    cost = [999, 999]
    for clause in re.split(r"[.;]", head):
        for i, name in enumerate(names):
            for x in re.finditer(r"\b" + re.escape(name.lower()) + r"\b", clause):
                for t in re.finditer(cue, clause):
                    cost[i] = min(
                        cost[i],
                        len(clause[min(x.start(), t.start()) : max(x.start(), t.start())].split()),
                    )
    return int(np.argmin(cost))


def grammar(text):
    """Known-template positive control. Match text strings, never outcome fields."""
    head = text.split("Filed record")[0].strip()
    names = choices(text)
    out = []
    for variants in TEXT.values():
        for pat in variants:
            for a, b in [names, names[::-1]]:
                for side in [0, 1]:
                    if head == render(pat, a, b, side):
                        out.append(names.index([a, b][side]))
    assert len(out) == 1
    return out[0]


def render(pat, a, b, side):
    return re.sub(r"\[([^|]+)\|([^\]]+)\]", lambda m: m[side + 1], pat).format(a=a, b=b)


def rewrite(src):
    """Rewrite the 640 original held-out notices in their fixed split order."""
    data = []
    rng = np.random.default_rng(1709)
    schedule = {}
    for typ in sorted({r["extra"]["phenomenon"] for r in src}):
        tasks = [(fam, j) for fam in TEXT for j in range(4)] * 5
        rng.shuffle(tasks)
        schedule[typ] = tasks
    for i, (a, b) in enumerate(zip(src[::2], src[1::2], strict=True)):
        fam, j = schedule[a["extra"]["phenomenon"]].pop()
        names = choices(a["context_text"])
        aliases = names[:: (-1 if rng.integers(2) else 1)]
        for r in (a, b):
            body = r["context_text"].replace(r["extra"]["disposition"], "").strip()
            assert body.startswith("Filed record")
            side = aliases.index(r["extra"]["oracle_operative_record"])
            text = render(TEXT[fam][j], *aliases, side) + " " + body
            assert records(text) == records(r["context_text"])
            data.append(dict(r, context_text=text, family=fam, version=j))
        x, y = [d["context_text"] for d in data[-2:]]
        assert (
            x != y
            and Counter(x.split()) != Counter()
            and Counter(re.findall(r"\w+", x.lower())) == Counter(re.findall(r"\w+", y.lower()))
        )
        assert [m for m in x.split() if m.strip(".,") in aliases] == [
            m for m in y.split() if m.strip(".,") in aliases
        ]
    assert set(Counter((r["family"], r["version"]) for r in data).values()) == {40}
    return data
