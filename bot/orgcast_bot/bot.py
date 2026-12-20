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


KEY_FOR = {"openrouter/": "OPENROUTER_API_KEY", "gemini/": "GEMINI_API_KEY", "groq/": "GROQ_API_KEY"}
# Google and Groq keys are used on their free tiers, with no billing set up.
FREE_TIER = ("gemini/", "groq/")


def is_free(model: str) -> bool:
    return model.endswith(":free") or model.startswith(FREE_TIER)


def key_name(model: str) -> str | None:
    return next((var for prefix, var in KEY_FOR.items() if model.startswith(prefix)), None)


def model_list(setting: str | None) -> list[str]:
    # BOT_MODEL may name several models, comma separated: the first is the main one and the
    # others take over when it is busy or failing. A model whose key is not saved yet is left
    # out, so a backup can be named before its key exists.
    models = [m.strip() for m in (setting or "").split(",") if m.strip()] or [DEFAULT_MODEL]
    ready = [m for m in models if not key_name(m) or os.getenv(key_name(m))]
    return ready or models


def _llm(model: str, alone: bool = True) -> GeneralLlm:
    # Current Claude models reject sampling parameters, so temperature is left unset.
    # Free reasoning models can think for minutes, hence the long timeout. Their shared capacity
    # is often rate-limited upstream, so a free model on its own gets extra tries, while one with
    # a backup hands over sooner.
    tries = (6 if alone else 3) if is_free(model) else 2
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

    def _models(self) -> list:
        if getattr(self, "_model_pool", None) is None:
            main = self.get_llm("default", "llm")
            backups = [m for m in model_list(os.getenv("BOT_MODEL"))[1:] if m != getattr(main, "model", None)]
            self._model_pool = [main] + [_llm(m, alone=False) for m in backups]
        return self._model_pool

    def _next_turn(self) -> int:
        self._turn = getattr(self, "_turn", -1) + 1
        return self._turn

    async def _invoke(self, prompt: str, models: list, start: int = 0) -> str:
        errors = []
        for step in range(len(models)):
            llm = models[(start + step) % len(models)]
            try:
                async with self._call_gate():
                    return await llm.invoke(prompt)
            except Exception as error:
                if len(models) == 1:
                    raise
                name = getattr(llm, "model", "model")
                errors.append(f"{name}: {str(error)[:300]}")
                logger.warning(f"{name} failed, handing over to the next model: {str(error)[:300]}")
        raise RuntimeError("Every model failed. " + " | ".join(errors))

    @classmethod
    def _llm_config_defaults(cls) -> dict[str, str | GeneralLlm | None]:
        models = model_list(os.getenv("BOT_MODEL"))
        if has_asknews():
            researcher: str | GeneralLlm = "asknews/news-summaries"
        else:
            researcher = _llm(research_model(models[0]), alone=len(models) == 1)
        return {
            "default": _llm(models[0], alone=len(models) == 1),
            "researcher": researcher,
            "summarizer": None,
            "parser": None,
        }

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
                main = getattr(self.get_llm("default", "llm"), "model", None)
                models = self._models() if researcher.model == main else [researcher]
                research = await self._invoke(prompts.research(question, can_search(researcher.model)), models)
            else:
                research = ""
            logger.info(f"Research for {question.page_url}:\n{research}")
            return research

    async def _ask(self, prompt: str, parse):
        last_error: Exception | None = None
        # Each sample starts on the next model in turn, so with several models set the samples
        # of one question come from different vendors.
        start = self._next_turn()
        for _ in range(self._parse_attempts):
            text = await self._invoke(prompt, self._models(), start)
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
