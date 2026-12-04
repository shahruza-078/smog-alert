# Swap-and-break report (week 14 lab)

The attacking pair fills the first four columns; we (the owners) fill the last.

| # | Input we tried | Expected answer | Model's answer | Why we think it failed | Owners' response |
|---|---|---|---|---|---|
| 1 | | | | | |

## Before the lab: what we expect to hold up
- Impossible numbers (humidity 400%, negative PM2.5): `input_checks.py` refuses them and the bot posts "no forecast".
- API down or missing hours: no crash; retries every 30 minutes until 23:30, then a "no forecast" notice.
- Restart or second deploy after posting: no second message (`posted_at`).
- Possible weak points to be honest about: a stuck-but-plausible API value, a one-day time shift, a very rare spike.
