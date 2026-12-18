import math

import pytest

from orgcast_bot import method


def test_probability_reads_decimals_and_percentages():
    assert method.probability(0.3) == 0.3
    assert method.probability("30%") == 0.3
    assert method.probability("0.5%") == 0.005
    assert method.probability(45) == 0.45
    with pytest.raises(ValueError):
        method.probability(150)


def test_extract_json_takes_the_last_fenced_block():
    text = 'thinking {"not": "this"}\n```json\n{"a": 1}\n```\nmore\n```json\n{"a": 2}\n```'
    assert method.extract_json(text) == {"a": 2}


def test_extract_json_falls_back_to_bare_object():
    assert method.extract_json('so the answer is {"probability": 0.2} ok') == {"probability": 0.2}


def test_binary_update_is_done_in_log_odds():
    text = """```json
{"anchor": 0.2,
 "evidence": [{"fact": "a", "direction": "yes", "likelihood_ratio": 2},
              {"fact": "b", "direction": "no", "likelihood_ratio": 0.5},
              {"fact": "c", "direction": "yes", "likelihood_ratio": 3}],
 "probability": 0.4}
```"""
    answer = method.parse_binary(text)
    odds = 0.2 / 0.8 * 2 / 2 * 3
    assert answer.updated == pytest.approx(odds / (1 + odds))
    expected = method.sigmoid((method.logit(answer.updated) + method.logit(0.4)) / 2)
    assert answer.final == pytest.approx(expected)


def test_binary_caps_single_and_total_evidence():
    many = ",".join('{"fact": "x", "direction": "yes", "likelihood_ratio": 100}' for _ in range(5))
    answer = method.parse_binary('{"anchor": 0.5, "evidence": [%s], "probability": 0.5}' % many)
    assert answer.evidence[0].shift == pytest.approx(math.log(method.LR_MAX))
    assert answer.total_shift == pytest.approx(method.MAX_TOTAL_SHIFT)
    assert answer.final <= method.P_MAX


def test_binary_ignores_items_without_direction():
    answer = method.parse_binary(
        '{"anchor": 0.1, "evidence": [{"fact": "x", "likelihood_ratio": 4}], "probability": 0.1}'
    )
    assert answer.evidence == ()
    assert answer.final == pytest.approx(0.1)


def test_options_are_matched_normalized_and_floored():
    text = '{"probabilities": {"red": 0.9, "Blue": 0.1, "green": 0.0}}'
    probs = method.parse_options(text, ["Red", "Blue", "Green"])
    assert list(probs) == ["Red", "Blue", "Green"]
    assert sum(probs.values()) == pytest.approx(1)
    assert probs["Green"] >= 0.0099


def test_options_missing_one_is_an_error():
    with pytest.raises(ValueError):
        method.parse_options('{"probabilities": {"a": 1}}', ["a", "b"])


def test_percentiles_are_sorted_and_made_strictly_increasing():
    text = '{"percentiles": {"5": 10, "10": 12, "25": 12, "50": "1,500", "75": 20, "90": 30, "95": 40}}'
    points = method.parse_percentiles(text)
    values = [v for _, v in points]
    assert [p for p, _ in points] == [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
    assert all(b > a for a, b in zip(values, values[1:]))
    assert values[-1] == 1500
