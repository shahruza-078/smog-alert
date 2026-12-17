# Deployment note [B]

A stranger should be able to run, deploy, restart and roll back this service from this page alone. For "something is wrong" see [`runbook.md`](runbook.md); for why we chose this host see [`hosting_plan.md`](hosting_plan.md).

**Live app:** https://smog-tashkent-b7k2.fly.dev/ (public page; `/health` for the platform check; `/status` for the uptime monitor (503 when a job did not run); `/api/latest` for the newest forecast as JSON). Telegram channel: https://t.me/tashkent_smog_alert

## What runs where
| Part | Where |
|---|---|
| Server | Fly.io, one machine (shared-cpu-1x, 512 MB), region `fra`, app `smog-tashkent-b7k2`; HTTPS included; Fly restarts it after a crash (health check on `/health`) |
| Program | `python app.py` = public page + scheduler: evening forecast after 20:15 Tashkent time (retry every 30 min until 23:30), next-day real values after 07:05 |
| Database | SQLite file `/data/smog.db` on the Fly volume `smogdata`. Restarts and deploys do not touch it |
| Model | files in `models/` inside the image (`model_v0` and `model_v1`, `.joblib` + `.json`); v1 is served since 2026-12-12; the newest is used unless `MODEL_VERSION` pins one |
| Secrets | Fly secrets (`fly secrets set`), never in git; locally in `.env` (git-ignored, template in `.env.example`) |

## Environment variables
| Name | Where it is set | Meaning |
|---|---|---|
| `TELEGRAM_BOT_TOKEN` | Fly secret / `.env` | bot token from @BotFather. Secret: never paste it in chat, logs or git |
| `TELEGRAM_CHANNEL_ID` | Fly secret / `.env` | channel, for example `@tashkent_smog_alert` |
| `DATABASE_PATH` | `fly.toml` (`/data/smog.db`) | where the SQLite file lives (default `data/smog.db` locally) |
| `PORT` | `fly.toml` (`8080`) | port the page listens on |
| `DRY_RUN` | Fly secret, optional | `1` = compute and log forecasts but post nothing (rehearsal) |
| `MODEL_VERSION` | Fly secret, optional | pin a model version, for example `v1`; unset = newest in `models/` |

## First-time setup
    fly launch --no-deploy --copy-config --name <app-name>
    fly volumes create smogdata --region fra --size 1
    fly secrets set TELEGRAM_BOT_TOKEN=... TELEGRAM_CHANNEL_ID=@...
    fly secrets set DRY_RUN=1          # rehearsal: logs forecasts, posts nothing
    fly deploy --ha=false
    fly secrets unset DRY_RUN          # go live

## Deploy a change (every time)
1. Work on a branch, open a pull request, tests must pass (CI), the partner approves and merges.
2. From the project folder: `fly deploy --ha=false`.
3. Check: the page opens, `/health` says `ok`, `/api/latest` returns JSON, and the next evening post is a single message.

## Release a new model version
1. A trains and saves the model with `train.py` (see its options for the version name): it writes `models/model_<version>.joblib` and `.json` (CV and test scores inside).
2. Pull request with the new files, partner approves, merge. A new version is added, an old one is never changed (v1 is tagged and kept).
3. `fly deploy --ha=false`. The newest version in `models/` is used automatically, or pin it: `fly secrets set MODEL_VERSION=v2`.
4. The page and every log row show the model version.

## Rollback
- Bad model: `fly secrets set MODEL_VERSION=<previous version>` (takes effect after the machine restarts) or `fly secrets unset MODEL_VERSION` to return to the newest.
- Bad code: `fly releases`, then `fly deploy --image <image-of-previous-release> --ha=false`.

## Restart test (do before the demo, record the result)
1. Open the public page and note the "Last forecasts" table.
2. `fly machine list`, then `fly machine restart <id>`.
3. After about 30 seconds: `/health` says `ok`, the table is unchanged, there is no second post in the channel.

| Date | What we did | Result |
|---|---|---|
| Week 11 (end of Nov 2026) | restart and a second deploy right after a forecast was posted | page and `/health` came back, no duplicate post, database rows unchanged |
| 2026-12-05 | deploy of the hardened server at 22:39, after the 20:15 post | `/api/latest` and the page answer; the channel has one post for that evening (no second post), checked on 2026-12-17 |

## Backup of the database (weekly, and before any deploy that changes the schema)
    python backup_db.py          # saves backups/smog-YYYY-MM-DD.db (folder is git-ignored)
Fly also keeps automatic volume snapshots (5 days). Restore: `fly ssh sftp shell`, then `put <backup file> /data/smog.db`, then `fly machine restart <id>`.

## What we log (told to users)
Only air-quality numbers, weather numbers, our forecasts and the real values. Nothing about subscribers. No access log is kept.

### Notice for channel subscribers (pinned in the channel)
> This channel posts a daily PM2.5 air-quality forecast for Tashkent. We store only air-quality and weather numbers, our forecasts and the real values. We do not collect any information about subscribers (Telegram does not tell us who reads the channel). Questions or feedback: write to @xshakhzod1. Forecasts are not medical advice.

## After the course
    fly apps destroy smog-tashkent-b7k2     # stops all charges; also deletes the volume

## Second data source (AQICN)
- The scheduler calls `second_source.collect()` once an hour and writes one row to `AQICN_LOG_PATH` (`/data/aqicn_log.csv` on the volume, so it survives deploys). It is only for comparison with Open-Meteo, not an input of the forecast.
- Secret on the server (type it yourself, never paste it into a chat, a file in git or a screenshot): `fly secrets set AQICN_TOKEN=<your token>` (this restarts the machine once; do it right before a deploy). Locally the token lives in `.env`.
- Check: the page's "Service status" card shows `Second data source ... -> logged` within the first hour after a start. `skipped: AQICN_TOKEN is not set` means the secret is missing.
- Backups: `python backup_db.py` downloads the AQICN log too. The log has no history anywhere else, so a lost volume would lose it for good.
