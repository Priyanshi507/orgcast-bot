from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys

import dotenv
import requests
from forecasting_tools import MetaculusClient

from .bot import OrgCastBot, is_free, model_list

MODES = ("test", "tournament", "minibench")


def targets(mode: str) -> list:
    if mode == "test":
        return ["bot-testing-area"]
    if mode == "minibench":
        return [MetaculusClient.CURRENT_MINIBENCH_ID]
    # The season's tournament id is built into forecasting-tools; BOT_TOURNAMENTS
    # overrides it when a new season starts before the library is updated.
    override = os.getenv("BOT_TOURNAMENTS")
    if override:
        return [t.strip() for t in override.split(",") if t.strip()]
    return [MetaculusClient.CURRENT_AI_COMPETITION_ID, MetaculusClient.CURRENT_MINIBENCH_ID]


def missing_settings() -> list[str]:
    missing = [] if os.getenv("METACULUS_TOKEN") else ["METACULUS_TOKEN"]
    model = os.getenv("BOT_MODEL") or "openrouter/"
    if model.startswith("openrouter/") and not os.getenv("OPENROUTER_API_KEY"):
        missing.append("OPENROUTER_API_KEY")
    return missing


def free_requests_left() -> int | None:
    # OpenRouter caps free-model requests per UTC day, so a run with nothing left stops early
    # instead of failing on every question.
    models = model_list(os.getenv("BOT_MODEL"))
    if not all(m.startswith("openrouter/") and is_free(m) for m in models):
        return None
    try:
        response = requests.get(
            "https://openrouter.ai/api/v1/key",
            headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
            timeout=30,
        )
        response.raise_for_status()
        return int(response.json()["data"]["free_model_daily_requests"]["remaining"])
    except Exception as error:
        logging.warning(f"Could not read the free request allowance: {error}")
        return None


async def forecast_all(bot: OrgCastBot, tournaments: list) -> tuple[list, list]:
    # One event loop for every tournament, because the bot's semaphore binds to the loop it first runs in.
    reports, broken = [], []
    for tournament in tournaments:
        try:
            reports += await bot.forecast_on_tournament(tournament, return_exceptions=True)
        except Exception:
            logging.exception(f"Could not forecast on {tournament}")
            broken.append(tournament)
    return reports, broken


def main() -> int:
    dotenv.load_dotenv()
    parser = argparse.ArgumentParser(prog="orgcast_bot")
    parser.add_argument("--mode", choices=MODES, default="test")
    parser.add_argument("--dry-run", action="store_true", help="forecast but post nothing to Metaculus")
    parser.add_argument("--samples", type=int, default=int(os.getenv("BOT_SAMPLES") or 3))
    parser.add_argument("--reports", default=os.getenv("BOT_REPORTS_DIR"), help="folder to save reports to")
    parser.add_argument("--quiet", action="store_true",
                        help="log only warnings and counts, so public logs never show live forecasts")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")

    missing = missing_settings()
    if missing:
        print(f"Missing settings: {', '.join(missing)}", file=sys.stderr)
        return 2

    left = free_requests_left()
    if left is not None:
        print(f"Free model requests left today: {left}")
        if left == 0:
            print("Nothing forecast, because today's free requests are used up")
            return 0

    bot = OrgCastBot(
        research_reports_per_question=1,
        predictions_per_research_report=args.samples,
        publish_reports_to_metaculus=not args.dry_run,
        folder_to_save_reports_to=args.reports,
        # Tournament rules allow one forecast per question, so never forecast twice there.
        skip_previously_forecasted_questions=args.mode != "test",
        enable_summarize_research=False,
        extra_metadata_in_explanation=True,
    )
    if args.reports:
        os.makedirs(args.reports, exist_ok=True)

    reports, broken = asyncio.run(forecast_all(bot, targets(args.mode)))
    failed = [r for r in reports if isinstance(r, BaseException)]
    if args.quiet:
        print(f"Forecast {len(reports) - len(failed)} questions, {len(failed)} failed, "
              f"{len(broken)} tournaments unreachable")
    elif reports:
        bot.log_report_summary(reports, raise_errors=False)
    return 1 if broken or failed else 0


if __name__ == "__main__":
    sys.exit(main())
