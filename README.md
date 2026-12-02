# Tashkent smog alert (PM2.5 forecast)

Predicts tomorrow's daily mean PM2.5 and an unhealthy-day flag for Tashkent, for a school that decides the evening before whether PE lessons move indoors.

Live page: https://smog-tashkent-b7k2.fly.dev/ (latest forecast, public accuracy, service status)  
Telegram channel: https://t.me/tashkent_smog_alert

Data: [Open-Meteo](https://open-meteo.com/) (air quality and weather). PM2.5 here is modelled data for the grid cell around Tashkent, not a ground sensor.

## How to run (Windows, from the project folder)

    py -3.12 -m venv venv
    venv\Scripts\Activate.ps1          (PowerShell)   or   venv\Scripts\activate   (Command Prompt)
    pip install -r requirements-dev.txt
    python data_sources.py --to-db     # download history, write data/*.csv, fill the database
    python train.py                    # cross-validate the baselines (train data only), update the log
    python train.py --save             # also save models/model_v0.joblib + .json
    python -m pytest -q                # offline tests

## Files

| File | Owner | Purpose |
|---|---|---|
| `config.py` | A | all shared constants |
| `split_config.json` | A | test dates, decided once. Do not edit |
| `data_sources.py` | A | download, hourly to daily table, `load_train()` |
| `features.py` | A | model inputs (lags, rolling means, season) and next-day targets |
| `ml/baselines.py` | A | `PersistenceRegressor` (tomorrow = today) |
| `train.py` | A | time-ordered CV of the baselines, experiment log, saves model v0 |
| `predict.py` | A | `load_model()` and `predict_tomorrow()`, called by B's jobs |
| `logs/experiment_log.csv` | A | every training run, including failures. Never delete rows |
| `tests/test_data.py`, `tests/test_ml.py` | A | data and ML tests (no internet needed) |
| `docs/CONTRACTS.md` | A + B | what we agreed so our parts fit |
| `docs/data_plan.md` | A | week 9 data plan |
| `docs/WEEK9_B_TASKS.md` | B | week 9 tasks for the service side |
| `db.py` | B | SQLite: `daily_data` and `predictions`, no duplicate rows |
| `jobs.py` | B | evening job (forecast and post) and next-day job (fill in the real value) |
| `telegram_client.py` | B | posting to the channel with retries, `DRY_RUN` mode, token never logged |
| `input_checks.py` | B | refuses impossible input values, the bot then says "no forecast" |
| `app.py` | B | public page with accuracy and status, `/health`, the daily schedule |
| `Dockerfile`, `fly.toml` | B | image and Fly.io settings (one machine, volume `/data`) |
| `tests/test_db.py`, `tests/test_jobs.py`, `tests/test_app.py`, `tests/test_input_checks.py` | B | service tests (no internet needed) |
| `docs/hosting_plan.md`, `docs/deployment.md`, `docs/runbook.md` | B | hosting comparison, deploy, rollback, backup, restart test, incident runbook |

Coming later: `promote.py`, `release_eval.py` (A).

## How the service runs (B)

Every evening after 20:15 (Tashkent) the service downloads the latest hours from Open-Meteo, makes tomorrow's forecast with the newest model in `models/`, logs it and posts it to the channel once. Every morning after 07:05 it writes the real value next to yesterday's forecast, which feeds the public accuracy numbers. Secrets (`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHANNEL_ID`) are never in git: locally in `.env`, on the server as Fly secrets. Deploy, rollback and backup steps are in `docs/deployment.md`.

## Operations and project rules

- Machine-readable latest forecast: `/api/latest` (JSON). Health check: `/health`.
- What to do when something breaks: [`docs/runbook.md`](docs/runbook.md). Deploy, rollback, backup: [`docs/deployment.md`](docs/deployment.md).
- Team rules: [`CONTRIBUTING.md`](CONTRIBUTING.md). Version history: [`CHANGELOG.md`](CHANGELOG.md). Licence: MIT.
- Every pull request runs the tests automatically (GitHub Actions).

## What we store

Only air-quality and weather numbers, our forecasts and the real values. Nothing about channel subscribers.
