# Monitoring report (week 14, one page)

Numbers from the live page (https://smog-tashkent-b7k2.fly.dev/) and the channel, checked on 2026-12-17. The service has served v0 (persistence) from 2026-11-29 and v1 from 2026-12-12.

## Users and predictions per day
- Predictions: one forecast per evening, posted once after 20:15 Tashkent time. 18 posts from 2026-11-29 to 2026-12-16, no duplicates, no missed evening.
- Days with "no forecast": 0.
- Real values: filled every morning after 07:05 (last on 2026-12-17 07:05).
- Users: Telegram shows 3 to 10 views per post, falling from about 10 in late November to about 3 in mid-December. The service does not store who reads.

## Live metric next to the offline metric
| | MAE (µg/m³) | Unhealthy days caught | False alarms |
|---|---|---|---|
| Cross-validation, v1 (training data) | 3.64 | recall 0.82 | precision 0.54 |
| Test set, v1 (59 days, opened once) | 5.52 | 25 of 32 | 6 |
| Live, all 17 checked days (v0 + v1) | 11.0 | 8 of 11 | 3 |
| Live, rule "tomorrow = today" on the same days | 11.8 | | |
| Live, v1 only (5 days, 12 to 16 Dec) | about 9.2 | 2 of 3 | 1 |

Why live is worse than offline:
- All live days are in December. Past winters already had about twice the error of the rest of the year (linear regression: winters 4.92, 6.41, 5.58; rest of year 3.01; `logs/winter_by_year.csv`).
- Live December 2026 is very smoky: 11 of 17 checked days were unhealthy, against 13% of training days.
- 17 days is a small sample: three v0 days (3, 5 and 6 December, errors 30, 24 and 21) carry 40% of the total error.
- Features are cut at 20:00 in both training and live, so this is not a leak; the persistence rule on the page uses the same 20:00 value.

## Inputs unlike the training data
- `input_checks.py` refused no value and no Open-Meteo hours were missing so far: 0 "no forecast" days.
- Live PM2.5 is far above the training average: the real values from 1 to 16 December average about 28 µg/m³, above the warning level. The test period showed the same shift (54% unhealthy days).
- Stuck or stale feeds: refused since 2026-12-17 (`input_checks.check_hourly`; 6 identical hours in a row, or no hour after 17:00). Thresholds come from 3 years of real data (longest identical run 4 hours).
- Ground station: the public page compares Open-Meteo with the AQICN station day by day (agreement on the warning level and the average difference).

## The v2 decision
- Candidates in week 14 (cross-validation, same folds): bagging 3.61, random forest 3.62, linear regression (v1) 3.64, gradient boosting 3.71, AdaBoost 3.90. The differences are far below the spread between folds (about 0.8), and recall is lower than v1's (0.57 to 0.61 against 0.64).
- Tomorrow's weather as an input (`weather_forecast_experiment.py`, 2026-12-17, same CV): linear regression 3.64 -> 3.52, gradient boosting 3.65 -> 3.44; winter 5.63 -> 5.38; flag recall 0.82 -> 0.87 (precision 0.54 -> 0.51). This is an upper bound: the archived "forecast" is close to the real weather, because true day-ahead forecasts are only archived from 2024.
- Promoted: **v1 stays**. No v2 is released: the ensembles do not beat v1 clearly, the weather gain is an upper bound inside the fold spread, and the test set cannot be opened a second time. Next step for a v2: collect true day-ahead forecasts every evening (from the forecast API at 20:00) and compare v1 and v2 on the same live days.
