import asyncio
import os

import pytest
from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion, NumericQuestion
from forecasting_tools.data_models.questions import DiscreteQuestion

from orgcast_bot.bot import DEFAULT_MODEL, OrgCastBot, _llm

ANSWERS = {
    "Options:": '```json\n{"probabilities": {"A": 0.6, "B": 0.3, "C": 0.1}}\n```',
    "Units:": '```json\n{"status_quo": 40, "trend": 45, "percentiles": '
    '{"5": 20, "10": 25, "25": 33, "50": 42, "75": 52, "90": 60, "95": 66}}\n```',
}
BINARY = (
    'Status quo favours no.\n```json\n{"anchor": 0.2, "evidence": '
    '[{"fact": "x", "direction": "yes", "likelihood_ratio": 2}], "probability": 0.3}\n```'
)


class FakeLlm:
    def __init__(self, broken_first=False):
        self.prompts = []
        self.broken_first = broken_first

    async def invoke(self, prompt, system_prompt=None):
        self.prompts.append(prompt)
        if self.broken_first and len(self.prompts) == 1:
            return "no json here"
        for marker, answer in ANSWERS.items():
            if marker in prompt:
                return answer
        return BINARY


def make_bot(llm):
    bot = OrgCastBot(predictions_per_research_report=3, publish_reports_to_metaculus=False,
                     enable_summarize_research=False)
    bot.get_llm = lambda purpose="default", guarantee_type=None: llm if purpose == "default" else None
    bot._model_pool = [llm]
    return bot


def run(bot, question):
    return asyncio.run(bot.forecast_question(question))


def test_binary_end_to_end():
    llm = FakeLlm()
    report = run(make_bot(llm), BinaryQuestion(question_text="Will it rain?", page_url="https://example.org/1"))
    assert len(llm.prompts) == 3
    assert "likelihood ratio" in llm.prompts[0]
    assert 0.2 < report.prediction < 0.35
    assert "Anchor 0.200" in report.explanation


def test_unreadable_answer_is_asked_again():
    llm = FakeLlm(broken_first=True)
    report = run(make_bot(llm), BinaryQuestion(question_text="Will it rain?", page_url="https://example.org/1"))
    assert len(llm.prompts) == 4
    assert 0.2 < report.prediction < 0.35


def test_multiple_choice_end_to_end():
    question = MultipleChoiceQuestion(question_text="Which?", options=["A", "B", "C"], page_url="https://example.org/2")
    report = run(make_bot(FakeLlm()), question)
    probs = {o.option_name: o.probability for o in report.prediction.predicted_options}
    assert probs["A"] == pytest.approx(0.6)
    assert sum(probs.values()) == pytest.approx(1)


def test_numeric_end_to_end():
    question = NumericQuestion(question_text="How many?", page_url="https://example.org/3", lower_bound=0,
                               upper_bound=100, open_lower_bound=False, open_upper_bound=True)
    report = run(make_bot(FakeLlm()), question)
    cdf = [p.percentile for p in report.prediction.get_cdf()]
    assert len(cdf) == 201
    assert all(b >= a for a, b in zip(cdf, cdf[1:]))


def test_discrete_end_to_end():
    question = DiscreteQuestion(question_text="How many goals?", page_url="https://example.org/4", lower_bound=-0.5,
                                upper_bound=100.5, open_lower_bound=False, open_upper_bound=True, cdf_size=102)
    llm = FakeLlm()
    report = run(make_bot(llm), question)
    assert "whole number" in llm.prompts[0]
    assert len(report.prediction.get_cdf()) == 102


def test_date_questions_are_skipped_not_failed():
    from datetime import datetime, timezone

    from forecasting_tools import DateQuestion

    date_question = DateQuestion(
        question_text="When?", page_url="https://example.org/5",
        lower_bound=datetime(2027, 1, 1, tzinfo=timezone.utc), upper_bound=datetime(2028, 1, 1, tzinfo=timezone.utc),
        open_lower_bound=False, open_upper_bound=False,
    )
    binary = BinaryQuestion(question_text="Will it rain?", page_url="https://example.org/1")
    reports = asyncio.run(make_bot(FakeLlm()).forecast_questions([date_question, binary], return_exceptions=True))
    assert len(reports) == 1
    assert not isinstance(reports[0], BaseException)


def test_research_without_search_is_told_not_to_invent_news():
    from orgcast_bot import prompts

    question = BinaryQuestion(question_text="Will it rain?", page_url="https://example.org/1")
    assert prompts.research(question).startswith("You are researching")
    assert "never invent recent news" in prompts.research(question, can_search=False)


class SlowFreeLlm(FakeLlm):
    model = "openrouter/z-ai/glm-5.3:free"

    def __init__(self):
        super().__init__()
        self.running = 0
        self.most_at_once = 0

    async def invoke(self, prompt, system_prompt=None):
        self.running += 1
        self.most_at_once = max(self.most_at_once, self.running)
        await asyncio.sleep(0.01)
        self.running -= 1
        return await super().invoke(prompt, system_prompt)


def test_free_model_gets_one_call_at_a_time_and_more_tries():
    llm = SlowFreeLlm()
    bot = make_bot(llm)
    questions = [BinaryQuestion(question_text=f"Will thing {i} happen?", id_of_question=i,
                                page_url=f"https://example.com/{i}") for i in range(3)]
    asyncio.run(bot.forecast_questions(questions))
    assert len(llm.prompts) == 9
    assert llm.most_at_once == 1
    assert _llm("openrouter/z-ai/glm-5.3:free").allowed_tries > _llm(DEFAULT_MODEL).allowed_tries


class BusyLlm(FakeLlm):
    def __init__(self, model):
        super().__init__()
        self.model = model

    async def invoke(self, prompt, system_prompt=None):
        self.prompts.append(prompt)
        raise RuntimeError(f"{self.model} is temporarily rate-limited upstream")


class NamedLlm(FakeLlm):
    def __init__(self, model):
        super().__init__()
        self.model = model


def test_busy_model_hands_over_to_the_backup():
    busy, backup = BusyLlm("openrouter/z-ai/glm-5.3:free"), NamedLlm("openrouter/nvidia/nemotron:free")
    bot = make_bot(busy)
    bot._model_pool = [busy, backup]
    report = run(bot, BinaryQuestion(question_text="Will it rain?", page_url="https://example.org/1"))
    assert len(backup.prompts) == 3
    assert 0.2 < report.prediction < 0.35


def test_samples_take_turns_across_models():
    first, second = NamedLlm("openrouter/a:free"), NamedLlm("openrouter/b:free")
    bot = make_bot(first)
    bot._model_pool = [first, second]
    run(bot, BinaryQuestion(question_text="Will it rain?", page_url="https://example.org/1"))
    assert (len(first.prompts), len(second.prompts)) == (2, 1)


def test_every_model_busy_fails_the_question_with_both_reasons():
    first, second = BusyLlm("openrouter/a:free"), BusyLlm("openrouter/b:free")
    bot = make_bot(first)
    bot._model_pool = [first, second]
    with pytest.raises(Exception, match="Every model failed"):
        asyncio.run(bot._invoke("prompt", bot._models()))


def test_bot_model_can_list_backups(monkeypatch):
    from orgcast_bot.bot import model_list

    monkeypatch.setenv("BOT_MODEL", " openrouter/a:free , openrouter/b:free ")
    assert model_list(os.environ["BOT_MODEL"]) == ["openrouter/a:free", "openrouter/b:free"]
    llms = OrgCastBot._llm_config_defaults()
    assert llms["default"].model == "openrouter/a:free"
    assert llms["default"].allowed_tries < _llm("openrouter/a:free").allowed_tries
    assert model_list("") == [DEFAULT_MODEL]


def test_backup_without_a_key_is_left_out(monkeypatch):
    from orgcast_bot.bot import is_free, model_list

    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    setting = "gemini/gemini-3.5-flash,openrouter/a:free"
    assert model_list(setting) == ["openrouter/a:free"]
    monkeypatch.setenv("GEMINI_API_KEY", "g")
    assert model_list(setting) == ["gemini/gemini-3.5-flash", "openrouter/a:free"]
    assert is_free("gemini/gemini-3.5-flash") and is_free("groq/openai/gpt-oss-120b")
