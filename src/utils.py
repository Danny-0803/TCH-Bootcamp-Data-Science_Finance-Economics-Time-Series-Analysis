# shared helpers so every notebook loads data and scores models the same way

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"

INDICES = ["S&P 500", "NASDAQ", "Dow Jones"]
MACRO_TARGETS = ["inflation", "unemployment", "fed_funds"]

# train on 2020-2023, test on 2024 onwards (same split for every model)
TEST_START = "2024-01-01"


def load_daily():
    df = pd.read_csv(PROC / "daily_clean.csv", parse_dates=["date"])
    return df


def load_monthly():
    df = pd.read_csv(PROC / "monthly_clean.csv", parse_dates=["date"], index_col="date")
    return df


def load_features():
    df = pd.read_csv(PROC / "daily_features.csv", parse_dates=["date"])
    return df


# ---- metrics ----

def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mape(y, p):
    # in %, blows up when y is close to 0 (daily returns!) so read it with care
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    mask = y != 0
    return float(np.mean(np.abs((y[mask] - p[mask]) / y[mask])) * 100)


def direction_acc(y, p):
    # how often we get the sign right, more useful than MAPE for returns
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    mask = p != 0          # a forecast of exactly 0 has no direction (random walk model)
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.sign(y[mask]) == np.sign(p[mask])) * 100)


def score(y, p):
    return {"MAE": mae(y, p), "RMSE": rmse(y, p), "MAPE": mape(y, p)}


# ---- saving predictions ----
# everyone saves predictions in the same long format so notebook 07 and the
# dashboard can just read one file:
# date, freq, target, series, model, actual, pred, lower, upper

PRED_COLS = ["date", "freq", "target", "series", "model", "actual", "pred", "lower", "upper"]


def make_pred_frame(dates, actual, pred, freq, target, series, model, lower=None, upper=None):
    out = pd.DataFrame({
        "date": pd.to_datetime(dates),
        "freq": freq,
        "target": target,
        "series": series,
        "model": model,
        "actual": np.asarray(actual, dtype=float),
        "pred": np.asarray(pred, dtype=float),
        "lower": np.nan if lower is None else np.asarray(lower, dtype=float),
        "upper": np.nan if upper is None else np.asarray(upper, dtype=float),
    })
    return out[PRED_COLS]


def save_preds(df, name):
    # one csv per notebook, e.g. results/preds_04_classical.csv
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / f"preds_{name}.csv", index=False)
    print(f"saved {len(df)} predictions -> results/preds_{name}.csv")


def load_all_preds():
    files = sorted(RESULTS.glob("preds_*.csv"))
    return pd.concat([pd.read_csv(f, parse_dates=["date"]) for f in files], ignore_index=True)


def savefig(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.png", dpi=120, bbox_inches="tight")
