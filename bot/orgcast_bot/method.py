"""Turns a model's structured answer into a forecast.

The model is asked for an outside-view anchor and a list of evidence items with
likelihood ratios. The update is done here, in code, so every forecast can be
traced back to the anchor and the evidence that moved it.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

P_MIN, P_MAX = 0.01, 0.99
LR_MIN, LR_MAX = 1 / 6, 6.0
MAX_TOTAL_SHIFT = math.log(30)


def logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def clip(p: float, lo: float = P_MIN, hi: float = P_MAX) -> float:
    return min(max(p, lo), hi)


def extract_json(text: str) -> dict:
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidates = fenced[::-1] or [text[text.find("{") : text.rfind("}") + 1]]
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("No JSON object found in the model's answer")


def probability(value) -> float:
    text = str(value).strip()
    number = float(text.rstrip("%"))
    if text.endswith("%") or number > 1:
        number /= 100
    if math.isnan(number) or not 0 <= number <= 1:
        raise ValueError(f"Not a probability: {value!r}")
    return number


@dataclass(frozen=True)
class Evidence:
    fact: str
    favours_yes: bool
    likelihood_ratio: float

    @property
    def shift(self) -> float:
        ratio = min(max(self.likelihood_ratio, 1.0), LR_MAX)
        return math.log(ratio) if self.favours_yes else -math.log(ratio)


def parse_evidence(items) -> list[Evidence]:
    evidence = []
    for item in items or []:
        direction = str(item.get("direction", "")).strip().lower()
        if direction not in ("yes", "no"):
            continue
        ratio = float(item.get("likelihood_ratio", 1))
        if ratio < 1:
            ratio = 1 / max(ratio, 1 / LR_MAX)
        evidence.append(Evidence(str(item.get("fact", "")), direction == "yes", ratio))
    return evidence


@dataclass(frozen=True)
class BinaryAnswer:
    anchor: float
    evidence: tuple[Evidence, ...]
    holistic: float

    @property
    def total_shift(self) -> float:
        raw = sum(e.shift for e in self.evidence)
        return max(-MAX_TOTAL_SHIFT, min(MAX_TOTAL_SHIFT, raw))

    @property
    def updated(self) -> float:
        return sigmoid(logit(self.anchor) + self.total_shift)

    @property
    def final(self) -> float:
        # The explicit update and the model's own overall judgement fail in
        # different ways (double-counted evidence vs. ignored base rates), so
        # they are averaged in log-odds.
        return clip(sigmoid((logit(self.updated) + logit(self.holistic)) / 2))


def parse_binary(text: str) -> BinaryAnswer:
    data = extract_json(text)
    return BinaryAnswer(
        anchor=clip(probability(data["anchor"]), 0.001, 0.999),
        evidence=tuple(parse_evidence(data.get("evidence"))),
        holistic=clip(probability(data["probability"]), 0.001, 0.999),
    )


def parse_options(text: str, options: list[str]) -> dict[str, float]:
    data = extract_json(text)
    raw = data.get("probabilities", data)
    lookup = {k.strip().lower(): v for k, v in raw.items()}
    values = []
    for option in options:
        key = option.strip().lower()
        if key not in lookup:
            raise ValueError(f"Missing option {option!r} in the model's answer")
        values.append(max(probability(lookup[key]), 0.0))
    return normalize(dict(zip(options, values)))


def normalize(probs: dict[str, float]) -> dict[str, float]:
    total = sum(probs.values())
    if total <= 0:
        raise ValueError("Option probabilities sum to zero")
    floor = min(0.01, 0.5 / len(probs))
    scaled = {k: v / total for k, v in probs.items()}
    lifted = {k: max(v, floor) for k, v in scaled.items()}
    total = sum(lifted.values())
    result = {k: v / total for k, v in lifted.items()}
    last = list(result)[-1]
    result[last] = 1 - sum(v for k, v in result.items() if k != last)
    return result


PERCENTILES = (5, 10, 25, 50, 75, 90, 95)


def parse_percentiles(text: str) -> list[tuple[float, float]]:
    data = extract_json(text)
    raw = data.get("percentiles", data)
    points = []
    for p in PERCENTILES:
        value = raw.get(str(p), raw.get(p))
        if value is None:
            raise ValueError(f"Missing percentile {p} in the model's answer")
        points.append((p / 100, float(str(value).replace(",", ""))))
    return strictly_increasing(points)


def strictly_increasing(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    values = sorted(v for _, v in points)
    span = (values[-1] - values[0]) or max(abs(values[0]), 1.0)
    step = span * 1e-4
    fixed = []
    for (p, _), v in zip(points, values):
        if fixed and v <= fixed[-1][1]:
            v = fixed[-1][1] + step
        fixed.append((p, v))
    return fixed
