# Runbook: what to do when something is wrong

Live page: https://smog-tashkent-b7k2.fly.dev/  ·  Health: `/health`  ·  Logs: `fly logs` (run in the project folder)

| Symptom | Likely cause | What to do |
|---|---|---|
| No post by 21:00 Tashkent | Open-Meteo down, or the app restarted | `fly status`, `fly logs`. The job retries every 30 min until 23:30. If still nothing, the page shows "Days we posted no forecast". Post a short manual note in the channel. |
| Page does not open | Machine stopped or crashed | `fly status`; `fly machine restart <id>`. Data is on the volume and survives. |
| Two posts for one day | Should not happen (`posted_at` guard) | `fly ssh console`, check the `predictions` table, tell A. Delete the extra message in Telegram. |
| Telegram 401 / 403 in logs | Token revoked, or bot not admin of the channel | Check the bot is admin. New token from @BotFather, then `fly secrets set TELEGRAM_BOT_TOKEN=...` (type it yourself, never paste it in chat). |
| Token leaked (chat, log, git) | Human error | `/revoke` in @BotFather, set the new token as a Fly secret, remove it from wherever it leaked. |
| Bad new model | Release mistake | `fly secrets set MODEL_VERSION=v0` brings back the previous model in one step. See `docs/deployment.md` for full rollback. |
| Weird forecast values | Bad input data | `input_checks.py` refuses impossible values and the bot says "no forecast". Check the hourly data for that day. |

Backup (weekly): `python backup_db.py` in the project folder saves `backups/smog-<date>.db`.
