from __future__ import annotations

import json
from datetime import datetime, timezone

from .method import PERCENTILES


def _when(value) -> str:
    return value.strftime("%Y-%m-%d") if value else "not stated"


def question_block(question) -> str:
    part = (
        f"\nThis is one question in a group; it is about: {question.group_question_option}\n"
        if question.group_question_option
        else ""
    )
    return f"""Question: {question.question_text}
{part}
Background:
{question.background_info or "None given."}

Resolution criteria:
{question.resolution_criteria or "None given."}

Fine print:
{question.fine_print or "None given."}

Today: {datetime.now(timezone.utc).strftime("%Y-%m-%d")}
Forecasting closes: {_when(question.close_time)}
Scheduled resolution: {_when(question.scheduled_resolution_time)}"""


RESEARCH = """You are researching a forecasting question for a forecaster.
Report the facts that bear on how it will resolve: the current state of things,
the latest relevant news with dates, scheduled events before the resolution
date, and any numbers that would serve as base rates or trends. If the outcome
is already known or nearly certain from public information, say so plainly and
cite it. Do not give a forecast.

{question}"""


_METHOD = """Work in this order and write your reasoning before the JSON.

1. Status quo: what happens if nothing changes between today and the
   resolution date? How much time is left?
2. Outside view: name one to three reference classes of similar past
   situations and the rate at which they resolved each way. Prefer counts you
   can justify over impressions. When the question asks whether something
   happens by a date, think in terms of a rate per week or month over the
   time that is left.
3. Inside view: list the specific facts from the research and the question
   that should move you away from that anchor."""


BINARY = """You are an expert forecaster scored by log score, so overconfidence
is punished hard and so is vagueness.

{question}

Research notes:
{research}

""" + _METHOD + """
   For each fact give its direction ("yes" or "no") and a likelihood ratio:
   how many times more likely you would be to see this fact if the question
   resolved that way than if it resolved the other way. Most single facts
   deserve ratios between 1.2 and 3. Do not list the same signal twice.
4. Give your own overall probability, after weighing everything.

End with a JSON block exactly like this:
```json
{{"anchor": 0.30,
  "evidence": [{{"fact": "...", "direction": "yes", "likelihood_ratio": 1.5}}],
  "probability": 0.35}}
```"""


MULTIPLE_CHOICE = """You are an expert forecaster scored by log score, so give no
option a probability so low that a surprise would be ruinous.

{question}

Options: {options}

Research notes:
{research}

""" + _METHOD + """
4. Give a probability for every option. They must sum to 1.

End with a JSON block that uses the option names exactly as given:
```json
{{"probabilities": {example}}}
```"""


NUMERIC = """You are an expert forecaster scored on the whole probability
distribution you give, so a distribution that is too narrow costs more than
one that is a little too wide.

{question}

Units: {units}
{bounds}

Research notes:
{research}

""" + _METHOD + """
4. Give the value if nothing changes, the value if the current trend
   continues, and then your percentiles. The 5th and 95th percentiles should
   cover outcomes you would find surprising but not impossible.

Write plain numbers in the units above, never scientific notation.
End with a JSON block like this:
```json
{{"status_quo": 0, "trend": 0, "percentiles": {{{percentile_keys}}}}}
```"""


def binary(question, research: str) -> str:
    return BINARY.format(question=question_block(question), research=research or "None.")


def multiple_choice(question, research: str) -> str:
    example = json.dumps({o: 0.0 for o in question.options})
    return MULTIPLE_CHOICE.format(
        question=question_block(question),
        options=question.options,
        research=research or "None.",
        example=example,
    )


def numeric(question, research: str) -> str:
    lower = question.nominal_lower_bound if question.nominal_lower_bound is not None else question.lower_bound
    upper = question.nominal_upper_bound if question.nominal_upper_bound is not None else question.upper_bound
    lines = [
        f"The outcome is probably not below {lower}." if question.open_lower_bound
        else f"The outcome cannot be below {lower}.",
        f"The outcome is probably not above {upper}." if question.open_upper_bound
        else f"The outcome cannot be above {upper}.",
    ]
    if type(question).__name__ == "DiscreteQuestion":
        lines.append("The outcome is a whole number.")
    return NUMERIC.format(
        question=question_block(question),
        units=question.unit_of_measure or "not stated, infer them from the question",
        bounds="\n".join(lines),
        research=research or "None.",
        percentile_keys=", ".join(f'"{p}": 0' for p in PERCENTILES),
    )


OFFLINE_NOTE = """You cannot search the web. Say where your knowledge ends and
treat anything after that as unknown; never invent recent news or numbers.

"""


def research(question, can_search: bool = True) -> str:
    text = RESEARCH.format(question=question_block(question))
    return text if can_search else OFFLINE_NOTE + text
