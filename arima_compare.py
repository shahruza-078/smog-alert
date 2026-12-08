"""arima_compare.py  [A]  Week 12: a classic time-series model (ARIMA / SARIMA with weather inputs).

    pip install statsmodels                  # not needed by the app, only for this comparison
    python arima_compare.py                  # AR lags 2,3 + today's PM2.5 and wind as inputs
    python arima_compare.py --seasonal 7     # add a weekly seasonal AR term (SARIMA)

Why only lags 2 and 3 and no moving-average part?
  At 20:00 of day D we do NOT know the full day D yet (the hours after 20:00 are missing).
  In the series z(D) = PM2.5 of day D+1, the lag-1 value z(D-1) is exactly that unknown full day D.
  So the model may use lag 2 and older only. A pure AR model with these lags and no MA part gives
  an honest one-step forecast; a standard ARIMA(1,0,1) would cheat by using lag 1.

Same data, same time-ordered folds, same gap and same metrics as train.py, so the numbers can be
compared with the other models. NOT served by the app (it needs the whole history, not one row).
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

import config
import data_sources
import features
import train

EXOG = ["pm25_today", "wind_today"]


def evaluate(daily, ar_lags=(2, 3), seasonal=0, exog_cols=EXOG, threshold=None):
    try:
        from statsmodels.tsa.statespace.sarimax import SARIMAX
    except ImportError:
        raise SystemExit("statsmodels is not installed. Run:  pip install statsmodels")
    thr = config.UNHEALTHY_THRESHOLD if threshold is None else float(threshold)
    tr = data_sources.load_train(daily)                                    # TRAIN ROWS ONLY
    X, y, y_clf = features.make_dataset(tr, thr)
    cont = features._continuous(tr)
    z = cont["pm25_full"].shift(-1)                                       # z(D) = PM2.5 of day D+1
    ex = cont[list(exog_cols)].interpolate(limit_direction="both").fillna(cont[list(exog_cols)].median())
    ex = (ex - ex.mean()) / ex.std()
    mask = [1 if lag in ar_lags else 0 for lag in range(1, max(ar_lags) + 1)]
    assert mask[0] == 0, "lag 1 is not allowed: it would use the unfinished day D"
    seasonal_order = (1, 0, 0, seasonal) if seasonal else (0, 0, 0, 0)

    pred = pd.Series(np.nan, index=X.index)
    maes = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr_i, va_i in TimeSeriesSplit(n_splits=train.N_SPLITS, gap=train.CV_GAP).split(X):
            fit_end, val_dates = X.index[tr_i[-1]], X.index[va_i]
            fit = SARIMAX(z.loc[:fit_end], exog=ex.loc[:fit_end], order=(mask, 0, 0), trend="c",
                          seasonal_order=seasonal_order, freq="D").fit(disp=False)
            rest = slice(fit_end + pd.Timedelta(days=1), val_dates.max())
            one_step = fit.extend(z.loc[rest], exog=ex.loc[rest]).predict()   # uses only lags >= 2
            p = one_step.reindex(val_dates)
            pred.loc[val_dates] = p.clip(lower=0).to_numpy()
            maes.append(float(np.nanmean(np.abs(y.loc[val_dates].to_numpy() - p.clip(lower=0).to_numpy()))))
    seen = pred.notna()
    flag = (pred[seen] >= thr).astype(int)
    real = y_clf[seen]
    tp = int(((flag == 1) & (real == 1)).sum())
    mae = float(np.mean(maes))
    valid = bool(np.isfinite(mae) and mae < 100)       # an unstable fit gives absurd numbers: do not trust them
    return {"valid": valid, "mae": mae, "mae_std": float(np.std(maes)),
            "recall": tp / int(real.sum()) if real.sum() else None,
            "precision": tp / int(flag.sum()) if flag.sum() else None,
            "ar_lags": list(ar_lags), "seasonal": seasonal, "exog": list(exog_cols), "oof": pred}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["db", "csv"], default="db")
    ap.add_argument("--seasonal", type=int, default=0, help="seasonal period for a SARIMA term, e.g. 7")
    ap.add_argument("--ar-lags", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--threshold", type=float, default=None)
    a = ap.parse_args()
    thr = config.UNHEALTHY_THRESHOLD if a.threshold is None else a.threshold
    r = evaluate(train.load_daily(a.source), tuple(a.ar_lags), a.seasonal, threshold=thr)
    name = f"sarimax_ar{''.join(map(str, a.ar_lags))}" + (f"_s{a.seasonal}" if a.seasonal else "")
    fmt = lambda v: "n/a" if v is None else f"{v:.2f}"
    if not r["valid"]:
        print(f"{name}: INVALID. The fit became numerically unstable (MAE is absurd). Not a real result.")
        train.log_run(train.LOGS_DIR / "experiment_log.csv", f"{name} ({train.N_SPLITS}-fold time CV, threshold {thr:g})",
                      "Classic time-series model with a seasonal term (instructor allowed)",
                      "INVALID: the fit became numerically unstable", "No - unstable, result not used")
        return
    print(f"{name}: MAE {r['mae']:.2f} +/- {r['mae_std']:.2f}; recall {fmt(r['recall'])}; precision {fmt(r['precision'])}")
    train.log_run(train.LOGS_DIR / "experiment_log.csv", f"{name} ({train.N_SPLITS}-fold time CV, threshold {thr:g})",
                  "Classic time-series model (instructor allowed). Lag 1 left out: day D is unfinished at 20:00. "
                  f"Inputs: {', '.join(r['exog'])}",
                  f"MAE {r['mae']:.2f} +/- {r['mae_std']:.2f}; recall {fmt(r['recall'])}; precision {fmt(r['precision'])}",
                  "Decide: compare with linear regression")


if __name__ == "__main__":
    main()
