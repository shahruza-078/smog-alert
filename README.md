# Tashkent smog alert (PM2.5 forecast)

Predicts tomorrow's daily mean PM2.5 and an unhealthy-day flag for Tashkent, for a school that decides the evening before whether PE lessons move indoors.

Live link: https://smog-tashkent-b7k2.fly.dev/ (latest forecast, public accuracy, service status)  
Telegram channel: https://t.me/tashkent_smog_alert

## Result

Offline (time-ordered cross-validation on training data only, unhealthy = 25 µg/m³; see `logs/experiment_log.csv`):

| Model | MAE (µg/m³) | Recall (unhealthy days) | Precision |
|---|---|---|---|
| Dummy (median) | 6.17 | 0.00 | n/a |
| Smart baseline: tomorrow = today (released as v0) | 4.42 | 0.52 | 0.62 |
| Linear regression (released as v1, number) | 3.64 | 0.64 | 0.66 |
| Logistic regression, balanced, cutoff 0.4 (v1, flag) | | 0.82 | 0.54 |

Test set (59 days, 2026-09-25 to 2026-11-22, opened once on 2026-12-08, `logs/release_eval_v1.json`): v1 MAE 5.52 µg/m³ (persistence 6.01, dummy 10.99); flag recall 0.78, precision 0.81 (25 of 32 unhealthy days caught, 6 false alarms).

Live (model v1 since 2026-12-12; 17 checked days by 2026-12-17): MAE 11.0 µg/m³ against 11.8 for "tomorrow = today" on the same information; 8 of 11 unhealthy days caught, 3 false alarms. All live days are in December, the hardest month (see `logs/winter_by_year.csv`). Current numbers are always on the live page.

## Architecture

```mermaid
flowchart LR
    OM[Open-Meteo API] --> DS[data_sources.py]
    DS --> DB[(SQLite on Fly volume)]
    TR[train.py] --> REG[models/ model_v0, model_v1]
    DB --> EV[evening job]
    REG --> EV
    EV --> LOG[predictions log in DB]
    EV --> TG[Telegram channel]
    OM --> NJ[next-day job]
    NJ -->|real value = label| LOG
    LOG --> PAGE[public page and /api/latest]
```

The evening job, the next-day job and the web page run in one process (`app.py`) on one Fly.io machine; the database lives on a volume, so restarts and deploys keep it.

## Data

Hourly PM2.5 and weather for Tashkent from [Open-Meteo](https://open-meteo.com/) (air quality and weather APIs), grouped into daily rows (features use only hours before 20:00, the time we post). PM2.5 here is modelled data for the grid cell around Tashkent, not a ground sensor. Cleaning: missing hours are checked and impossible values are refused (`input_checks.py`); the bot then posts "no forecast" instead of a wrong number. Test period is locked in `split_config.json` and is used once. We log time, input, forecast, confidence, model version and later the real value; see "What we store" below.

## How to run (Windows, from the project folder)

    py -3.12 -m venv venv
    venv\Scripts\Activate.ps1          (PowerShell)   or   venv\Scripts\activate   (Command Prompt)
    pip install -r requirements-dev.txt
    python data_sources.py --to-db     # download history, write data/*.csv, fill the database
    python train.py                    # cross-validate the baselines (train data only), update the log
    python train.py --save             # also save models/model_v0.joblib + .json
    python train.py --all-sets         # week 11: compare feature sets (base, trend, trend_weather)
    python error_analysis.py --kmeans 4   # week 11: worst-20 worksheet, error structure, regimes
    python check_same_answer.py        # does the model repeat what the bot logged?
    python app.py                      # run the service locally (DRY_RUN=1 posts nothing)
    python -m pytest -q                # offline tests

## How to deploy

Server: Fly.io (one machine, region fra, volume `smogdata` at `/data`). Secrets `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHANNEL_ID` are Fly secrets (never in git). Deploy with `fly deploy --ha=false`. A new model is released by adding `models/model_<version>.joblib/.json` and deploying; pin it with `fly secrets set MODEL_VERSION=<version>`; roll back by setting it back. Details, restart test and backup: [`docs/deployment.md`](docs/deployment.md).

## What we learned

- Biggest error source: sudden winter smog jumps and weather changes the model cannot see (8 of the 20 worst days are rare events; winter error is about twice the rest of the year, every year). The data itself was clean.
- Change that helped most: a separate probability model for the unhealthy-day flag with a cutoff chosen for the client (recall 0.64 to 0.82 in cross-validation, 0.62 to 0.78 on the test set against persistence).
- What would help next: tomorrow's weather. Tested on the same cross-validation as an upper bound (`weather_forecast_experiment.py`): MAE 3.64 -> 3.44 with gradient boosting, flag recall 0.82 -> 0.87. Not released: it needs true day-ahead forecasts collected live.
- Main limitation: forecasts reuse today's air as the main signal, so sudden winter changes are missed; PM2.5 is modelled, so the page compares it with a real ground station (AQICN).

## Team

- A (Data & ML): data, features, baselines and models, split, threshold, model card, decision note.
- B (Service & Deployment): database, evening and next-day jobs, Telegram bot, public page, hosting, monitoring, deployment note, tests.

## Files

| File | Owner | Purpose |
|---|---|---|
| `config.py` | A | all shared constants |
| `split_config.json` | A | test dates, decided once. Do not edit |
| `data_sources.py` | A | download, hourly to daily table, `load_train()` |
| `features.py` | A | model inputs (lags, rolling means, season) and next-day targets |
| `ml/baselines.py` | A | `PersistenceRegressor` (tomorrow = today) |
| `train.py` | A | time-ordered CV of the models, experiment log, saves a model version (v0, v1) |
| `error_analysis.py` | A | week 11: error structure, worst-20 worksheet with suggested causes, k-means regimes |
| `check_same_answer.py` | A | replays logged forecasts and compares with what the bot logged |
| `predict.py` | A | `load_model()` and `predict_tomorrow()`, called by B's jobs |
| `logs/experiment_log.csv` | A | every training run, including failures. Never delete rows |
| `tests/test_data.py`, `tests/test_ml.py`, `tests/test_week11.py` | A | data and ML tests (no internet needed) |
| `docs/CONTRACTS.md` | A + B | what we agreed so our parts fit |
| `docs/data_plan.md` | A | week 9 data plan |
| `docs/WEEK9_B_TASKS.md` | B | week 9 tasks for the service side |
| `db.py` | B | SQLite: `daily_data` and `predictions`, no duplicate rows |
| `jobs.py` | B | evening job (forecast and post) and next-day job (fill in the real value) |
| `telegram_client.py` | B | posting to the channel with retries, `DRY_RUN` mode, token never logged |
| `input_checks.py` | B | refuses impossible, stuck or stale input, the bot then says "no forecast" |
| `weather_forecast_experiment.py` | B | week 15 experiment: tomorrow's weather as an input (upper bound), data in `data/daily_with_nextday_weather.csv.gz` |
| `app.py` | B | public page with accuracy, chance of an unhealthy day, ground-station check and status; `/health`, `/status`, `/api/latest`; rate limiting; the daily schedule |
| `Dockerfile`, `fly.toml` | B | image and Fly.io settings (one machine, volume `/data`) |
| `tests/test_db.py`, `tests/test_jobs.py`, `tests/test_app.py`, `tests/test_input_checks.py` | B | service tests (no internet needed) |
| `docs/hosting_plan.md`, `docs/deployment.md`, `docs/runbook.md` | B | hosting comparison, deploy, rollback, backup, restart test, incident runbook |
| `docs/model_card.md`, `docs/release_checklist.md`, `docs/monitoring_report.md`, `docs/swap_and_break.md` | A + B | handbook templates: model card, release checklist, week 14 monitoring report, swap-and-break report |

Release tools: `release_eval.py` (opens the test set once, A), `ensemble_compare.py` (week 14 ensembles and winter-by-year check, A). Release v1 is tagged `v1`; steps in [`docs/release_v1.md`](docs/release_v1.md), model details in [`docs/model_card.md`](docs/model_card.md).

## How the service runs (B)

Every evening after 20:15 (Tashkent) the service downloads the latest hours from Open-Meteo, makes tomorrow's forecast with the newest model in `models/`, logs it and posts it to the channel once. Every morning after 07:05 it writes the real value next to yesterday's forecast, which feeds the public accuracy numbers. Secrets (`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHANNEL_ID`) are never in git: locally in `.env`, on the server as Fly secrets. Deploy, rollback and backup steps are in `docs/deployment.md`.

## Operations and project rules

- Machine-readable latest forecast: `/api/latest` (JSON). Health check: `/health`.
- What to do when something breaks: [`docs/runbook.md`](docs/runbook.md). Deploy, rollback, backup: [`docs/deployment.md`](docs/deployment.md).
- Team rules: [`CONTRIBUTING.md`](CONTRIBUTING.md). Version history: [`CHANGELOG.md`](CHANGELOG.md). Licence: MIT.
- Every pull request runs the tests automatically (GitHub Actions).

## What we store

Only air-quality and weather numbers, our forecasts and the real values. Nothing about channel subscribers.
