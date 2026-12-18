from forecasting_tools import MetaculusClient

from orgcast_bot import __main__ as cli
from orgcast_bot.bot import (
    DEFAULT_MODEL,
    DEFAULT_RESEARCH_MODEL,
    OrgCastBot,
    can_search,
    research_model,
)


def test_empty_settings_from_actions_count_as_unset(monkeypatch):
    monkeypatch.setenv("BOT_MODEL", "")
    monkeypatch.setenv("METACULUS_TOKEN", "")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert cli.missing_settings() == ["METACULUS_TOKEN", "OPENROUTER_API_KEY"]
    assert OrgCastBot._llm_config_defaults()["default"].model == DEFAULT_MODEL


def test_tournament_targets_can_be_overridden(monkeypatch):
    monkeypatch.delenv("BOT_TOURNAMENTS", raising=False)
    assert cli.targets("tournament") == [
        MetaculusClient.CURRENT_AI_COMPETITION_ID,
        MetaculusClient.CURRENT_MINIBENCH_ID,
    ]
    monkeypatch.setenv("BOT_TOURNAMENTS", "spring-futureeval-2027, minibench")
    assert cli.targets("tournament") == ["spring-futureeval-2027", "minibench"]
    assert cli.targets("test") == ["bot-testing-area"]


def test_free_model_never_falls_back_to_paid_search(monkeypatch):
    for name in ("ASKNEWS_CLIENT_ID", "ASKNEWS_SECRET", "ASKNEWS_API_KEY", "BOT_RESEARCH_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("BOT_MODEL", "openrouter/z-ai/glm-5.3:free")
    llms = OrgCastBot._llm_config_defaults()
    assert llms["researcher"].model == "openrouter/z-ai/glm-5.3:free"
    assert not can_search(llms["researcher"].model)

    monkeypatch.setenv("BOT_MODEL", "")
    assert research_model(DEFAULT_MODEL) == DEFAULT_RESEARCH_MODEL
    assert can_search(DEFAULT_RESEARCH_MODEL)

    monkeypatch.setenv("BOT_RESEARCH_MODEL", "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free")
    assert research_model("anything") == "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free"


def test_asknews_api_key_alone_switches_research_to_asknews(monkeypatch):
    for name in ("ASKNEWS_CLIENT_ID", "ASKNEWS_SECRET"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ASKNEWS_API_KEY", "key")
    assert OrgCastBot._llm_config_defaults()["researcher"] == "asknews/news-summaries"


def test_quiet_run_prints_counts_only(monkeypatch, capsys):
    monkeypatch.setenv("METACULUS_TOKEN", "token")
    monkeypatch.setenv("OPENROUTER_API_KEY", "key")
    monkeypatch.setenv("BOT_MODEL", "")

    async def fake_forecast_all(bot, tournaments):
        return ["report", ValueError("rate limited")], []

    monkeypatch.setattr(cli, "forecast_all", fake_forecast_all)
    monkeypatch.setattr("sys.argv", ["orgcast_bot", "--mode", "tournament", "--quiet"])
    assert cli.main() == 1
    assert capsys.readouterr().out.strip() == "Forecast 1 questions, 1 failed, 0 tournaments unreachable"


class FakeResponse:
    def __init__(self, remaining):
        self.remaining = remaining

    def raise_for_status(self):
        pass

    def json(self):
        return {"data": {"free_model_daily_requests": {"used": 50, "limit": 50, "remaining": self.remaining}}}


def test_run_stops_early_when_free_requests_are_used_up(monkeypatch, capsys):
    monkeypatch.setenv("METACULUS_TOKEN", "token")
    monkeypatch.setenv("OPENROUTER_API_KEY", "key")
    monkeypatch.setenv("BOT_MODEL", "openrouter/a:free,openrouter/b:free")
    monkeypatch.setattr(cli.requests, "get", lambda *a, **k: FakeResponse(0))

    async def must_not_run(bot, tournaments):
        raise AssertionError("forecast with no free requests left")

    monkeypatch.setattr(cli, "forecast_all", must_not_run)
    monkeypatch.setattr("sys.argv", ["orgcast_bot", "--mode", "tournament", "--quiet"])
    assert cli.main() == 0
    assert "Free model requests left today: 0" in capsys.readouterr().out


def test_paid_models_skip_the_free_allowance_check(monkeypatch):
    monkeypatch.setenv("BOT_MODEL", "openrouter/z-ai/glm-5.3:free,openrouter/anthropic/claude-opus-5.5")
    monkeypatch.setattr(cli.requests, "get", lambda *a, **k: (_ for _ in ()).throw(AssertionError("called")))
    assert cli.free_requests_left() is None
