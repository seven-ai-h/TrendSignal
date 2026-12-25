"""Checks for the parts that are easy to get wrong, mostly "does it see the future?"."""
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from collect import parse_prices
from config import TICKERS, close_time, is_crypto
from features import FEATURES, build_features, headline_days
from metrics import daily_returns, direction_accuracy
from nlp import clean, find_tickers, score


@pytest.fixture(scope="module")
def fake():
    """Random prices and headlines. Only used to test the code, never for results."""
    rng = np.random.default_rng(0)
    prices, headlines = [], []
    for ticker in TICKERS:
        days = pd.date_range("2025-01-01", periods=200, freq="D" if is_crypto(ticker) else "B")
        close = 100 * np.cumprod(1 + rng.normal(0, 0.02, len(days)))
        prices.append(pd.DataFrame({"ticker": ticker, "date": days, "close": close,
                                    "volume": rng.uniform(1, 2, len(days))}))
        when = pd.Timestamp("2025-01-01", tz="UTC") + pd.to_timedelta(rng.uniform(0, 200, 400), "D")
        headlines.append(pd.DataFrame({"ticker": ticker, "created_at": when,
                                       "sentiment": rng.uniform(-1, 1, 400)}))
    return pd.concat(prices, ignore_index=True), pd.concat(headlines, ignore_index=True)


def test_features_do_not_change_when_the_future_does(fake):
    prices, headlines = fake
    cut = pd.Timestamp("2025-05-15")
    before = build_features(prices, headlines)

    changed_prices, changed_headlines = prices.copy(), headlines.copy()
    changed_prices.loc[prices["date"] > cut, ["close", "volume"]] *= 3
    # For stocks the future starts at 4 PM New York time, for crypto at midnight UTC.
    for ticker in TICKERS:
        later = (headlines["ticker"] == ticker) & (
            headlines["created_at"] > close_time(ticker, cut.date()))
        changed_headlines.loc[later, "sentiment"] = -0.9
    after = build_features(changed_prices, changed_headlines)

    columns = ["ticker", "date", *FEATURES]
    pd.testing.assert_frame_equal(before.loc[before["date"] <= cut, columns],
                                  after.loc[after["date"] <= cut, columns])


def test_next_return_is_the_following_day_and_empty_for_the_newest(fake):
    features = build_features(*fake)
    one = features[features["ticker"] == "NVDA"].reset_index(drop=True)
    assert one["next_return"].iloc[10] == pytest.approx(one["return_1d"].iloc[11])
    assert np.isnan(one["next_return"].iloc[-1])
    assert not features[list(FEATURES)].isna().any().any()


def test_friday_evening_headline_belongs_to_monday():
    days = pd.DataFrame({"ticker": "NVDA", "date": pd.to_datetime(["2025-06-06", "2025-06-09"])})
    days["close_time"] = pd.to_datetime([close_time("NVDA", d.date()) for d in days["date"]])
    days["close_time"] = days["close_time"].astype("datetime64[ns, UTC]")
    headlines = pd.DataFrame({"ticker": "NVDA", "sentiment": 0.0, "created_at": pd.to_datetime(
        ["2025-06-06 19:59", "2025-06-06 22:00"], utc=True)})
    assert list(headline_days(headlines, days)["date"].dt.day) == [6, 9]


def test_todays_unfinished_price_is_skipped():
    stamps = [int(datetime(2025, 6, d, 13, 30, tzinfo=timezone.utc).timestamp()) for d in (5, 6)]
    payload = {"chart": {"result": [{
        "meta": {"exchangeTimezoneName": "America/New_York"}, "timestamp": stamps,
        "indicators": {"quote": [{k: [1, 1] for k in ("open", "high", "low", "volume")}],
                       "adjclose": [{"adjclose": [10.0, 11.0]}]}}]}}
    midday = datetime(2025, 6, 6, 17, tzinfo=timezone.utc)
    assert [r["date"] for r in parse_prices("NVDA", payload, midday)] == [date(2025, 6, 5)]
    assert len(parse_prices("NVDA", payload, midday + timedelta(hours=4))) == 2


def test_nlp():
    assert clean("Show HN: Faster AMD drivers [pdf] (2019)") == "Faster AMD drivers"
    assert find_tickers("AMD and Nvidia's new chips") == ["NVDA", "AMD"]
    assert find_tickers("Amdahl's law explained") == []
    assert all(score(word) == 0 for info in TICKERS.values() for word in info["words"])
    assert score("Nvidia profit soars to a record") > 0.3 > -0.3 > score("Tesla recall after crash")


def test_strategy_earns_only_when_holding_and_pays_costs():
    df = pd.DataFrame({"date": [1, 2, 3], "ticker": "A",
                       "predicted_return": [1, 1, -1], "actual_return": [2.0, -1.0, -5.0]})
    assert list(daily_returns(df).round(2)) == [1.95, -1.0, -0.05]
    assert direction_accuracy(df) == pytest.approx(200 / 3)
