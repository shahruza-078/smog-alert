# Second data source: AQICN (WAQI)  [A]

**Why a second source.** Open-Meteo PM2.5 is *modelled* for a grid cell. AQICN gives the reading of a *real ground station* (Tashkent Chilanzar, run by Uzhydromet). Two independent sources let us check how far the model values can be trusted. (The instructor asked for a source other than IQAir.)

**What we take.** The current PM2.5 reading (an AQI number, converted to µg/m³), temperature, humidity, wind, pressure, and AQICN's own forecast for tomorrow. Free API with a personal token (`AQICN_TOKEN` in `.env` / Fly secret, never in git).

**Limits (say them honestly in the report).**
- No history on the free plan: our log starts on the day we start collecting (`data/aqicn_log.csv`).
- One station, not a city average; Open-Meteo is a grid-cell value. Some difference is expected.
- The API gives AQI, not µg/m³. We convert with the US EPA table. The 2013 table (Good up to 12.0) is the one AQICN documents; the EPA changed it in 2024 (Good up to 9.0). `compare_sources.py --table 2024` shows which table fits Open-Meteo better.

**Use.** `python second_source.py` logs one reading (best: every hour, by B's scheduler: `second_source.collect()` never raises). `python compare_sources.py` compares the same hours with Open-Meteo: MAE, average difference, correlation, and how often both say "unhealthy".

**Use of the data.** Comparison and sanity check only. Not a training feature (no history for the training period).
