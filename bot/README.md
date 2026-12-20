# OrgCast tournament bot

A forecasting bot for the [Metaculus FutureEval](https://www.metaculus.com/futureeval/participate/)
tournaments (the seasonal bot tournament and MiniBench). It is the public proving ground
for the method OrgCast uses on teams' own questions.

## How it forecasts

For every question it gathers news (AskNews when configured, otherwise a web-searching
model through OpenRouter), then asks the model, three times independently, to:

1. state the status quo and the time left;
2. pick reference classes and give an outside-view **anchor**;
3. list the facts that should move it, each with a direction and a **likelihood ratio**;
4. give its own overall probability.

The update from the anchor is done in code, in log-odds, with each ratio capped at 6 and
the total move capped at 30x. That explicit update is averaged in log-odds with the
model's overall judgement, then the three samples are combined by median and kept
between 1% and 99%. Every forecast is posted with a private comment holding the full
reasoning and the numbers behind it, as the tournament rules require.

Multiple choice and numeric questions use the same outside-view-first steps; option
probabilities get a small floor, and numeric questions get seven percentiles from the
5th to the 95th. Date and conditional questions are not used in FutureEval and are skipped.

## Run it

Needs Python 3.11 to 3.13 and [uv](https://docs.astral.sh/uv/).

```
cd bot
uv sync
uv run pytest -q
cp .env.template .env        # then fill in your own values
uv run python -m orgcast_bot --mode test --dry-run
```

`--mode test` uses the Metaculus bot testing area, `--mode tournament` the current season
and MiniBench, `--mode minibench` MiniBench alone. `--dry-run` forecasts without posting.
In the tournaments the bot skips any question it has already forecast, since only one
forecast per question is allowed.

## Settings

| Name | Needed | What it is |
|---|---|---|
| `METACULUS_TOKEN` | yes | the bot account's token |
| `OPENROUTER_API_KEY` | yes | runs the model calls (free models need no card) |
| `GEMINI_API_KEY` | no | Google AI Studio key for `gemini/...` models, free tier |
| `GROQ_API_KEY` | no | Groq key for `groq/...` models, free tier |
| `ASKNEWS_API_KEY`, or `ASKNEWS_CLIENT_ID` and `ASKNEWS_SECRET` | no | news search; without them the bot searches through OpenRouter |
| `BOT_MODEL` | no | default `openrouter/anthropic/claude-opus-5.5`; a comma-separated list adds backup models |
| `BOT_RESEARCH_MODEL` | no | default `openrouter/anthropic/claude-sonnet-5.5:online`, or `BOT_MODEL` itself when that is a free model |
| `BOT_SAMPLES` | no | independent forecasts per question, default 3 |
| `BOT_TOURNAMENTS` | no | comma-separated tournament ids, for a new season before forecasting-tools is updated |

In GitHub, the token and keys go in the repository's Actions secrets and the rest in its
Actions variables. The hourly workflow only runs once the variable `BOT_ENABLED` is `true`.
It runs with `--quiet` and uploads no reports, so its public logs show only counts and
errors, never a forecast while the question is still open.

## Running at no cost

Between credit rounds the bot can run on a free OpenRouter model, for example
`BOT_MODEL=openrouter/z-ai/glm-5.3:free`. Without purchased credits OpenRouter allows 50
free requests a day at 20 a minute, and each question takes one request per sample plus
one for research, so `BOT_SAMPLES=2` keeps a normal day of tournament questions inside the
limit. Calls to a free model go one at a time, with extra retries, because parallel calls
trip its shared upstream rate limit.

A popular free model is often busy for long stretches, so `BOT_MODEL` can list more than
one, for example
`openrouter/z-ai/glm-5.3:free,openrouter/nvidia/nemotron-3-ultra-550b-a55b:free`. A call
that fails on one model moves to the next, and each sample starts on the next model in
turn, so one question's samples come from different vendors. Before forecasting, a run on
free models reads how many free requests are left today and stops early at zero instead of
failing every question. Each free model comes with its provider's own terms; NVIDIA's free
endpoint, for example, logs requests, which here only ever hold public Metaculus questions.

Google's and Groq's free tiers work as backups too, with `GEMINI_API_KEY` or
`GROQ_API_KEY` saved, for example
`gemini/gemini-3.5-flash,openrouter/z-ai/glm-5.3:free`. Both count their quota per model,
separately from OpenRouter's, and Google may use free-tier prompts to improve its products,
which is fine for public questions. A model whose key is not saved is left out of the list.

A free model never falls back to the paid search model: without AskNews it researches from
its own knowledge and is told not to invent recent news. AskNews gives registered Metaculus
bot makers free news search, which is the better research source.
