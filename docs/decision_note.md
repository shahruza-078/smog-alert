# Decision note (week 12 version)

Half a page when finished. Final version is due before the v1 release (week 13). Numbers are time-ordered cross-validation on the training part only (5 folds, 7-day gap). The test part has not been opened.

## 1. Who the client is
The instructor confirmed we decide this ourselves. The client is a school that decides the evening before whether PE lessons move indoors. We act as that school's adviser.

## 2. Metric and threshold: why they fit the client
- **Number forecast:** MAE in µg/m³ (the average size of the mistake, in a unit people understand).
- **Warning flag:** **recall** is the main metric. A missed unhealthy day (children outside in bad air) costs more than a false alarm (one lesson moved indoors for nothing). We also watch **precision** so the channel does not cry wolf every day.
- **Threshold:** share of training days at or above each level: 15 µg/m³ is 51%, 25 is 13%, 35 is 6%, 55 is 1%. The WHO value of 15 flags half of all days, so it cannot work as a warning. We use **25 µg/m³** (about one day in eight). Agreed between A and B on 29 November 2026. Reason: at 25 the alarm goes off about one day in eight, so people still take it seriously; at 15 it would go off every second day and the school would stop reacting to it.

## 3. Baselines to beat
| Model | MAE (µg/m³) | Recall | Precision |
|---|---|---|---|
| Dummy (median) | 6.17 | 0.00 | n/a |
| Persistence (tomorrow = today) | 4.42 | 0.52 | 0.62 |
| Linear regression | 3.64 | 0.64 | 0.66 |

Persistence is the rule to beat. Linear regression beats it, but still misses about a third of the unhealthy days.

## 4. Data fix we tried (week 11)
- **Error worksheet** (20 worst persistence forecasts): rare event 8, other 8, missing feature 3, typo/outlier 1. Data checks were clean: 0 duplicate dates, 0 gaps, 0 impossible values. So the data is not the problem.
- **Where it fails:** persistence misses 72 of 149 unhealthy days (MAE 8.6 on those days, against 3.8 on healthy days). Winter is worst (December MAE 8.0, summer 2.5). k-means found one hard group: cold, calm days with a lot of smog (25% of days, MAE 7.2 against 2.7 to 4.1 for the others).
- **Fix tried:** two extra feature sets, trend (today vs yesterday, last 3 hours vs today, today vs 7-day mean) and trend + weather change (temperature, pressure, wind change).
- **Result:** no real gain. Linear regression MAE 3.64 (base), 3.69 (trend), 3.71 (trend + weather); recall 0.64, 0.64, 0.66. We keep the base features.

## 5. Model change we tried (week 12)
| Model | MAE | Recall | Precision |
|---|---|---|---|
| kNN | 4.09 | 0.40 | 0.86 |
| Decision tree | 4.08 | 0.52 | 0.76 |
| Gradient boosting | 3.66 | 0.63 | 0.68 |
| ARIMA-style (lags 2 and 3 + inputs) | 4.32 | 0.57 | 0.63 |
| SARIMA with a weekly term | unstable, not used | | |

- The ARIMA-style model leaves out lag 1 on purpose: at 20:00 the full day D is not known yet.
- Gradient boosting ties with linear regression (the difference is far smaller than the noise between folds). We keep the simpler **linear regression** for the number.
- **The flag as its own task** (logistic regression gives a probability, so we can choose how sure it must be before the alarm):
  | Model, cutoff | Recall | Precision | Alarms |
  |---|---|---|---|
  | Linear regression flag | 0.64 | 0.66 | about 145 |
  | Logistic, balanced, 0.5 | 0.79 | 0.58 | 202 |
  | Logistic, balanced, 0.4 | 0.82 | 0.54 | 224 |
  | Logistic, plain, 0.2 | 0.71 | 0.63 | 169 |
- At cutoff 0.4 we catch about 25 more of the 149 unhealthy days, for about 40 more false alarms. Because a missed day costs more, this is our candidate. The final cutoff is set in week 13.

## 6. What the learning curve says (week 12)
Validation MAE of gradient boosting: 4.59 with 90 training days, 4.12 with 180, 3.34 with 365, then flat (3.3 to 3.4) up to 1077 days. Persistence on the same days: 4.00. **More data does not help after about one year.** What is missing is information, for example tomorrow's weather forecast (wind and precipitation clean the air).

## 7. Second data source
AQICN (a real ground station) is logged every hour from week 12. After about a week we compare it with Open-Meteo (`compare_sources.py`). It is a data-quality check, not a training input (no history on the free plan).

## 8. What we release as v1
- **Model:** linear regression for the number, balanced logistic regression for the flag, alarm at a probability of 0.4. Rule, fixed on the training data before the test: the highest cutoff that still catches at least 80% of unhealthy days (cross-validation: recall 0.82, precision 0.54).
- **Test result (opened once, 59 days, 32 of them unhealthy):** MAE 5.52 µg/m³ (persistence 6.01, dummy 10.99). Flag: recall 0.78, precision 0.81; 25 unhealthy days caught, 7 missed, 6 false alarms. Persistence caught 20, missed 12, with 7 false alarms.
- **Honest reading:** the flag is clearly better than persistence. The improvement in the number is uncertain: it is better in 86% of resamples, but the 95% range of the difference (−1.52 to +0.24) includes zero. The test period was much smokier than the training years (54% unhealthy days against 13%), so MAE is higher than in cross-validation and precision looks better than it will in a calmer period.
- **Why this one:** the client loses more from a missed day than from a false alarm, so the flag model with a probability is the right tool. Linear regression ties with gradient boosting and is simpler, so we keep it.
- **v2 ideas:** tomorrow's weather forecast as an input (wind and precipitation clean the air), retraining with the live days.

## 9. Update after release (17 December 2026)
- **Ensembles (instructor's list):** bagging 3.61, random forest 3.62, linear regression 3.64, gradient boosting 3.71, AdaBoost 3.90 (cross-validation MAE). Differences are smaller than the spread between folds (about 0.8), so none replaces v1.
- **Past winters:** error is about twice as high from December to February in every winter (linear regression 4.92, 6.41, 5.58 against 3.01 for the rest of the year). The model beats persistence in all three winters.
- **Tomorrow's weather (tried, upper bound):** with true tomorrow weather, MAE 3.52 against 3.64, flag recall 0.87 against 0.82, precision 0.51 against 0.54. Inside the fold spread, so v1 stays. A v2 needs real day-ahead forecasts collected live.
- **Live check, v0 (12 days):** average error 11.7 µg/m³, worst 29.8, on smoggy, fast-changing days. Too few days to judge v1 yet.
- **Second source (111 hours, AQICN station):** MAE 11.7, average +2.1, correlation 0.58, same healthy/unhealthy answer in 68% of hours. The 2024 conversion table gives the same picture.
- **Decision:** v1 stays. `promote.py` records any future change and can roll it back.