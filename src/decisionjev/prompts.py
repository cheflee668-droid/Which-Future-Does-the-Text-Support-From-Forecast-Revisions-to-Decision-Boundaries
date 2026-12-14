"""Verbatim option orders and prompts used in the paper."""

from .records import choices

LEVELS = (
    "clearly higher (major impact)",
    "higher (ordinary or small impact)",
    "unaffected (irrelevant or no net effect)",
    "lower (ordinary or small impact)",
    "clearly lower (major impact)",
)
LETTERS = "ABCDE"


def event_questions(background, scenario):
    prefix = (
        "Consider this conditional forecasting problem. Use the supplied domain information. "
        "Treat the event as true. Judge its net effect on the target over the coming month, "
        "compared with the same world without the event. Ignore unrelated trends. Reserve major "
        "impact for unusually large or severe shocks.\n\n"
        + background
        + "\n\nEvent: "
        + scenario
        + "\n\nRelative to the baseline, the target will most likely be:\n"
    )
    for shift in range(5):
        options = [f"{letter}. {LEVELS[(j + shift) % 5]}" for j, letter in enumerate(LETTERS)]
        yield prefix + "\n".join(options) + "\nRespond with one letter only."


def plan_questions(text):
    a, b = choices(text)
    for x, y in [(a, b), (b, a)]:
        yield (
            "A store received the following notice. Two plans are described. "
            "Read the ruling carefully. Which plan is currently in force for the forecast? "
            "Choose the authorized plan even if it leaves demand unchanged.\n\n"
            + text
            + "\n\nA. "
            + x
            + "\nB. "
            + y
            + "\nRespond with one letter only."
        )
