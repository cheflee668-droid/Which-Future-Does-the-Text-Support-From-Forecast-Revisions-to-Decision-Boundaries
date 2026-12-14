"""Extract both plan records without reading the authorization clause."""

import re
from dataclasses import dataclass

FILED = re.compile(
    r"Filed record (?P<name>\w+): (?:(?P<keep>the existing demand plan stays in force throughout the horizon)"
    r"|(?:there is a (?P<p>\d+)% chance that )?retail demand is (?P<mag>\d+)% (?P<sign>above|below)"
    r" the usual level from hour (?P<start>\d+) through hour (?P<end>\d+), inclusive)\."
)
DISPATCH = re.compile(
    r"\[(?P<name>\w+)\] (?:(?P<keep>Carry on at the usual demand level)"
    r"|For hours (?P<start>\d+) to (?P<end>\d+) inclusive, plan for demand "
    r"(?P<mag>\d+)% (?P<sign>higher|lower) than usual with odds of (?P<p>\d+) in 100)\."
)


@dataclass(frozen=True)
class Record:
    name: str
    start: int
    end: int
    magnitude: float
    probability: float


def records(notice):
    matches = [*FILED.finditer(notice), *DISPATCH.finditer(notice)]
    if len(matches) != 2 or matches[0]["name"] == matches[1]["name"]:
        raise ValueError(f"Expected two distinct candidate records: {notice}")
    result = []
    for m in matches:
        if m["keep"]:
            result.append(Record(m["name"], 0, -1, 0.0, 0.0))
        else:
            sign = -1 if m["sign"] in ("below", "lower") else 1
            result.append(
                Record(
                    m["name"],
                    int(m["start"]),
                    int(m["end"]),
                    sign * int(m["mag"]) / 100,
                    int(m["p"] or 100) / 100,
                )
            )
    return result


def choices(text: str) -> list[str]:
    return [item.name for item in records(text)]
