"""Test the models on the past year, then predict the next trading day."""
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sqlalchemy import text

from database import get_engine, read, upsert
from features import FEATURE_SETS, FEATURES, build_features
from metrics import summarize
from models import CANDIDATES, DAYS, MODELS

TEST_DAYS = 252   # about one year of trading days
RETRAIN_EVERY = 21  # about one month
KEYS = ["kind", "model", "ticker", "date"]


def make_samples(features: pd.DataFrame):
    """Stack each row with the four days before it: (samples, 5 days, features)."""
    X, rows = [], []
    for _, group in features.sort_values("date").groupby("ticker"):
        values = group[list(FEATURES)].to_numpy(float)
        for i in range(DAYS - 1, len(group)):
            X.append(values[i - DAYS + 1:i + 1])
            rows.append(group.iloc[i][["ticker", "date", "next_return"]])
    info = pd.DataFrame(rows).reset_index(drop=True)
    info["date"] = pd.to_datetime(info["date"])
    info["next_return"] = info["next_return"].astype(float)
    return np.array(X), info


def fit(name, X, y):
    """Train one model. Returns it with a function that scales its inputs."""
    scaler = StandardScaler().fit(X[:, -1])  # learns from training days only
    scale = lambda X: scaler.transform(X.reshape(-1, X.shape[2])).reshape(X.shape)
    model = CANDIDATES[name]()
    model.fit(scale(X), y)
    return model, scale


def test_period(info):
    """The newest year with known results. Models are never chosen on these days."""
    return np.sort(info.loc[info["next_return"].notna(), "date"].unique())[-TEST_DAYS:]


def validation_period(info):
    """The year before the test period. This is where models are compared and chosen."""
    return np.sort(info.loc[info["next_return"].notna(), "date"].unique())[-2 * TEST_DAYS:-TEST_DAYS]


def backtest(X, info, days, models=MODELS) -> pd.DataFrame:
    """Walk forward: train on everything before a month, predict that month, move on."""
    known = info["next_return"].notna()
    results = []
    for start in range(0, len(days), RETRAIN_EVERY):
        block = days[start:start + RETRAIN_EVERY]
        train = known & (info["date"] < block[0])
        test = known & info["date"].isin(block)
        for name in models:
            out = info.loc[test, ["ticker", "date"]].copy()
            out["model"] = name
            model, scale = fit(name, X[train], info.loc[train, "next_return"].to_numpy())
            out["predicted_return"] = model.predict(scale(X[test]))
            out["actual_return"] = info.loc[test, "next_return"]
            results.append(out)
    return pd.concat(results, ignore_index=True)


def predict_next(X, info):
    """Train on everything known, then predict from the newest day and explain why.

    To explain a prediction, set one feature to its average and predict again.
    The change is how much that feature mattered.
    """
    known = info["next_return"].notna()
    newest = info["date"] == info["date"].max()
    rows = info.loc[newest, ["ticker", "date"]].reset_index(drop=True)
    predictions, effects = [], np.zeros((len(rows), len(FEATURES)))
    for name in MODELS:
        model, scale = fit(name, X[known], info.loc[known, "next_return"].to_numpy())
        inputs = scale(X[newest])
        predicted = model.predict(inputs)
        predictions.append(rows.assign(model=name, predicted_return=predicted))
        if name == "Baseline":
            continue
        for i in range(len(FEATURES)):
            changed = inputs.copy()
            changed[:, :, i] = 0.0  # after scaling, 0 is the average
            effects[:, i] += (predicted - model.predict(changed)) / (len(MODELS) - 1)
    reasons = [rows.assign(feature=f, value=X[newest][:, -1, i], contribution=effects[:, i])
               for i, f in enumerate(FEATURES)]
    return pd.concat(predictions, ignore_index=True), pd.concat(reasons, ignore_index=True)


def save(backtest_rows, live_rows, reasons, info):
    with get_engine().begin() as conn:
        conn.execute(text("DELETE FROM predictions WHERE kind = 'backtest'"))
        upsert(conn, "predictions",
               backtest_rows.assign(kind="backtest").to_dict("records"), KEYS)
        # A live prediction is never changed after it is made. Only the real
        # result is filled in later, so the track record stays honest.
        upsert(conn, "predictions",
               live_rows.assign(kind="live").to_dict("records"), KEYS, update=False)
        upsert(conn, "reasons", reasons.to_dict("records"), ["ticker", "date", "feature"])
        known = info.dropna(subset=["next_return"])
        conn.execute(text("""UPDATE predictions SET actual_return = :next_return
                             WHERE kind = 'live' AND actual_return IS NULL
                               AND ticker = :ticker AND date = :date"""),
                     known[known["date"] >= known["date"].max() - pd.Timedelta(days=30)]
                     [["ticker", "date", "next_return"]].to_dict("records"))


def load_samples():
    prices = read("SELECT ticker, date, close, volume FROM prices")
    headlines = read("SELECT ticker, created_at, sentiment FROM headlines")
    return make_samples(build_features(prices, headlines))


def run() -> pd.DataFrame:
    X, info = load_samples()
    results = backtest(X, info, test_period(info))
    save(results, *predict_next(X, info), info)
    return summarize(results)


def compare() -> pd.DataFrame:
    """Repeat the backtest with fewer features, to see what the headlines add."""
    X, info = load_samples()
    tables = []
    for label, chosen in FEATURE_SETS.items():
        columns = [list(FEATURES).index(f) for f in chosen]
        table = summarize(backtest(X[:, :, columns], info, test_period(info))).rename_axis("model").reset_index()
        tables.append(table.assign(feature_set=label))
    result = pd.concat(tables, ignore_index=True)
    with get_engine().begin() as conn:
        upsert(conn, "feature_tests", result.to_dict("records"), ["feature_set", "model"])
    return result


if __name__ == "__main__":
    if sys.argv[1:] == ["compare"]:
        print(compare().round(3).to_string())
        sys.exit()
    print(run().round(3).to_string())
