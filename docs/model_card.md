# Model card: v1 (one page per release)

Status: **v1 released** (week 13). It replaces v0 (persistence, served since week 11). v0 stays in `models/` for rollback.

## What the model predicts, and for whom
Tomorrow's daily mean PM2.5 (µg/m³) in Tashkent, and a flag "unhealthy day" (daily mean at or above 25 µg/m³). The flag has its own model that gives the **chance** of an unhealthy day; the alarm goes off at 40% or more. For a school director who decides the evening before whether PE lessons move indoors, and for anyone who subscribes to the channel. Missing a bad day matters more than a false alarm, so the cutoff is set to catch at least 80% of unhealthy days in cross-validation.

## Model
- Number: linear regression on 17 inputs (today's PM2.5 before 20:00, yesterday and the days before, 3-day and 7-day means, today's weather, day of week and season). Standardised, gaps filled with the training median.
- Flag: logistic regression with balanced class weights, same 17 inputs, alarm at probability 0.4.
- Features of day D use only data before 20:00 of day D. Same code in training and in the bot.

## Training data
- Source: Open-Meteo air-quality and weather APIs, hourly, grouped into daily rows. PM2.5 is modelled for the grid cell around Tashkent, not measured by a ground sensor. A real ground station (AQICN) is logged from week 12 as a check, not as training data.
- Rows and dates: 1355 usable days, 2023-01-01 to 2026-09-16. 13% of them are unhealthy (at or above 25 µg/m³).
- Split by date, test period locked in `split_config.json` (2026-09-25 to 2026-11-23, 7-day gap). The test set was opened once, on release day.

## Offline results (cross-validation on training data, 5 time-ordered folds)
| Model | MAE (µg/m³) | Recall | Precision |
|---|---|---|---|
| Dummy (median) | 6.17 | 0.00 | n/a |
| Persistence (v0) | 4.42 | 0.52 | 0.62 |
| Linear regression (v1 number) | 3.64 | 0.64 | 0.66 |
| Logistic, balanced, cutoff 0.4 (v1 flag) | | 0.82 | 0.54 |

Also tried and not chosen: two extra feature sets (no gain), kNN (MAE 4.09), decision tree (4.08), gradient boosting (3.66, a tie with linear), ARIMA-style (4.32). Details in `logs/experiment_log.csv` and `docs/decision_note.md`.

## Test-set score (computed once, `release_eval.py`; 59 days, 2026-09-25 to 2026-11-22)
| | MAE (µg/m³) | Recall | Precision | Caught / missed / false alarms |
|---|---|---|---|---|
| v1 | 5.52 (95% range 4.52 to 6.53) | 0.78 | 0.81 | 25 / 7 / 6 (of 32 unhealthy days) |
| Persistence (v0 rule) | 6.01 | 0.62 | 0.74 | 20 / 12 / 7 |
| Dummy (median) | 10.99 | | | |

- The flag is clearly better than persistence: 5 more unhealthy days caught, one fewer false alarm.
- The number is better in 86% of resamples, but the 95% range of the difference (−1.52 to +0.24) includes zero. We do not claim a sure improvement of the number.
- The test period was much smokier than the training average: 32 of 59 days (54%) were unhealthy, against 13% in training. That is why the test MAE is higher than in cross-validation and why precision looks higher. Recall (0.78) is close to the cross-validation value (0.82).

## Known weaknesses (from error analysis)
- The worst forecasts are sudden smog jumps (8 of the 20 worst days are rare events) and weather changes the model cannot see. It does not know tomorrow's weather.
- Cold, calm winter days are the hardest group (25% of days, MAE 7.2 against 2.7 to 4.1 for other groups). Winter live error is larger than the offline average.
- The flag can raise a false alarm on a day with a forecast mean below 25, because it works with a probability. The post shows the chance, not only a verdict.
- One modelled source for training; the real-station comparison is still collecting data.
- Ideas for v2: tomorrow's weather forecast as an input, retraining with the live days.

## What the service logs and who can see it
Each forecast is logged with time, anonymised input summary, forecast, confidence, model version, and later the real value. Only air-quality and weather numbers are stored. Nothing about channel subscribers is collected (Telegram does not reveal who reads the channel). The accuracy numbers are public on the live page; the database itself is private.
