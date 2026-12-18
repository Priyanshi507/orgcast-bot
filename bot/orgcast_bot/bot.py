from __future__ import annotations

import asyncio
import logging
import os

from forecasting_tools import (
    AskNewsSearcher,
    BinaryQuestion,
    ConditionalQuestion,
    DateQuestion,
    ForecastBot,
    GeneralLlm,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOptionList,
    ReasonedPrediction,
)
from forecasting_tools.data_models.multiple_choice_report import PredictedOption

from . import method, prompts

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "openrouter/anthropic/claude-opus-5.5"
DEFAULT_RESEARCH_MODEL = "openrouter/anthropic/claude-sonnet-5.5:online"


def is_free(model: str) -> bool:
    return model.endswith(":free")


def _llm(model: str) -> GeneralLlm:
    # Current Claude models reject sampling parameters, so temperature is left unset.
    # Free reasoning models can think for minutes, hence the long timeout, and their shared
    # capacity is often rate-limited upstream, hence the extra tries.
    tries = 6 if is_free(model) else 2
    return GeneralLlm(model=model, temperature=None, timeout=600, allowed_tries=tries, max_tokens=32000)


def research_model(main_model: str) -> str:
    # A free main model must not fall back to a paid search model.
    if os.getenv("BOT_RESEARCH_MODEL"):
        return os.environ["BOT_RESEARCH_MODEL"]
    return main_model if is_free(main_model) else DEFAULT_RESEARCH_MODEL


def can_search(model: str) -> bool:
    return model.endswith(":online")


def has_asknews() -> bool:
    return bool(
        (os.getenv("ASKNEWS_CLIENT_ID") and os.getenv("ASKNEWS_SECRET"))
        or os.getenv("ASKNEWS_API_KEY")
    )


class OrgCastBot(ForecastBot):
    _max_concurrent_questions = 2
    _concurrency_limiter = asyncio.Semaphore(_max_concurrent_questions)
    _parse_attempts = 2

    def _call_gate(self) -> asyncio.Semaphore:
        # Parallel calls to a free model trip its upstream rate limit, so they go one at a time.
        if getattr(self, "_gate", None) is None:
            model = getattr(self.get_llm("default", "llm"), "model", "")
            self._gate = asyncio.Semaphore(1 if is_free(model) else 4)
        return self._gate

    @classmethod
    def _llm_config_defaults(cls) -> dict[str, str | GeneralLlm | None]:
        model = os.getenv("BOT_MODEL") or DEFAULT_MODEL
        if has_asknews():
            researcher: str | GeneralLlm = "asknews/news-summaries"
        else:
            researcher = _llm(research_model(model))
        return {"default": _llm(model), "researcher": researcher, "summarizer": None, "parser": None}

    async def forecast_questions(self, questions, return_exceptions: bool = False):
        unsupported = (DateQuestion, ConditionalQuestion)
        skipped = [q for q in questions if isinstance(q, unsupported)]
        for question in skipped:
            logger.info(f"Skipping {type(question).__name__} {question.page_url}: not used in FutureEval")
        kept = [q for q in questions if not isinstance(q, unsupported)]
        return await super().forecast_questions(kept, return_exceptions=return_exceptions)

    async def run_research(self, question: MetaculusQuestion) -> str:
        async with self._concurrency_limiter:
            researcher = self.get_llm("researcher")
            if researcher == "asknews/news-summaries":
                research = await AskNewsSearcher().call_preconfigured_version(
                    researcher, question.question_text
                )
            elif isinstance(researcher, GeneralLlm):
                async with self._call_gate():
                    research = await researcher.invoke(
                        prompts.research(question, can_search(researcher.model))
                    )
            else:
                research = ""
            logger.info(f"Research for {question.page_url}:\n{research}")
            return research

    async def _ask(self, prompt: str, parse):
        last_error: Exception | None = None
        for _ in range(self._parse_attempts):
            async with self._call_gate():
                text = await self.get_llm("default", "llm").invoke(prompt)
            try:
                return text, parse(text)
            except (ValueError, KeyError, TypeError) as error:
                last_error = error
                logger.warning(f"Could not read the model's answer: {error}")
        raise ValueError(f"Model answer unreadable after {self._parse_attempts} tries: {last_error}")

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        text, answer = await self._ask(prompts.binary(question, research), method.parse_binary)
        summary = (
            f"\n\nAnchor {answer.anchor:.3f}, after evidence {answer.updated:.3f}, "
            f"overall judgement {answer.holistic:.3f}, submitted {answer.final:.3f}."
        )
        logger.info(f"{question.page_url}: {summary.strip()}")
        return ReasonedPrediction(prediction_value=answer.final, reasoning=text + summary)

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        text, probs = await self._ask(
            prompts.multiple_choice(question, research),
            lambda t: method.parse_options(t, question.options),
        )
        prediction = PredictedOptionList(
            predicted_options=[PredictedOption(option_name=o, probability=p) for o, p in probs.items()]
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=text)

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        text, points = await self._ask(prompts.numeric(question, research), method.parse_percentiles)
        if question.zero_point is not None:
            floor = question.zero_point + abs(question.lower_bound - question.zero_point) * 1e-6
            points = method.strictly_increasing([(p, max(v, floor)) for p, v in points])
        distribution = NumericDistribution.from_question(
            [Percentile(percentile=p, value=v) for p, v in points], question
        )
        return ReasonedPrediction(prediction_value=distribution, reasoning=text)

    async def _run_forecast_on_date(self, question: DateQuestion, research: str):
        raise NotImplementedError("Date questions are not used in the FutureEval tournaments")

    async def _run_forecast_on_conditional(self, question, research: str):
        raise NotImplementedError("Conditional questions are not used in the FutureEval tournaments")
