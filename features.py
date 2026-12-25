"""Turn prices and headlines into one row of 18 features per ticker per trading day."""
import numpy as np
import pandas as pd

from config import close_time, is_crypto

FEATURES = {
    "headline_count": "headlines today",
    "headline_velocity": "headlines today vs last 5 days",
    "avg_sentiment": "average sentiment",
    "sentiment_spread": "how much headlines disagree",
    "bullish_share": "share of positive headlines",
    "bearish_share": "share of negative headlines",
    "sentiment_momentum": "sentiment vs last 3 days",
    "sentiment_volatility": "how much sentiment moves around",
    "sentiment_rank": "sentiment rank against other assets",
    "sentiment_trend": "sentiment trend (time series)",
    "sentiment_filled": "sentiment filled in from similar assets",
    "return_1d": "today's return",
    "return_3d": "3-day return",
    "return_5d": "5-day return",
    "volatility_5d": "5-day volatility",
    "volume_ratio": "volume vs 5-day average",
    "market_return": "average return of its group today",
    "day_of_week": "day of week",
}

# Used by `python train.py compare` to see which part of the project helps
SCORING = ["sentiment_trend", "sentiment_filled"]
HEADLINES = [f for f in FEATURES if "sentiment" in f or "headline" in f or f.endswith("ish_share")]
FEATURE_SETS = {
    "Prices only": [f for f in FEATURES if f not in HEADLINES],
    "Prices + headlines": [f for f in FEATURES if f not in SCORING],
    "Prices + headlines + scoring": list(FEATURES),
}


def headline_days(headlines: pd.DataFrame, days: pd.DataFrame) -> pd.DataFrame:
    """Give each headline the first trading day whose close came after it.

    A story posted Friday at 6 PM belongs to Monday, because nobody could have
    used it at Friday's close.
    """
    left = headlines.assign(created_at=pd.to_datetime(headlines["created_at"], utc=True)
                            .astype("datetime64[ns, UTC]")).sort_values("created_at")
    right = days[["ticker", "date", "close_time"]].sort_values("close_time")
    return pd.merge_asof(left, right, left_on="created_at", right_on="close_time",
                         by="ticker", direction="forward").dropna(subset=["date"])


def sentiment_trend(group: pd.DataFrame) -> pd.Series:
    """Time series step: a moving average where a headline's weight halves every 3 days.

    Days with more headlines count more. Only today and earlier days are used.
    """
    total = (group["avg_sentiment"] * group["headline_count"]).ewm(halflife=3).mean()
    count = group["headline_count"].ewm(halflife=3).mean()
    return (total / count).where(count > 0, 0.0)


def fill_from_similar(sentiment: pd.DataFrame, counts: pd.DataFrame,
                      history: int = 120, trust: float = 3.0) -> pd.DataFrame:
    """Collaborative filtering step, on a table of days (rows) by tickers (columns).

    Movie sites guess your rating from people with similar taste. Here we guess a
    ticker's sentiment from tickers whose sentiment moved like it in the past.
      1. Similarity = correlation over the previous `history` days, never today.
      2. Guess = the ticker's usual sentiment + how unusual similar tickers are today.
      3. Blend: many headlines -> trust the ticker's own score, few -> trust the guess.
    """
    known = sentiment.where(counts > 0)
    filled = pd.DataFrame(0.0, index=sentiment.index, columns=sentiment.columns)
    for i in range(20, len(known)):
        past, today, n = known.iloc[max(0, i - history):i], known.iloc[i], counts.iloc[i]
        usual = past.mean().fillna(0.0)
        similar = past.corr(min_periods=20).clip(lower=0).fillna(0.0).to_numpy(copy=True)
        np.fill_diagonal(similar, 0.0)
        unusual = today - usual
        weight = similar @ unusual.notna().to_numpy(float)
        push = similar @ unusual.fillna(0.0).to_numpy() / np.where(weight > 0, weight, 1.0)
        guess = usual + push
        filled.iloc[i] = (n * today.fillna(0.0) + trust * guess) / (n + trust)
    return filled


def build_features(prices: pd.DataFrame, headlines: pd.DataFrame) -> pd.DataFrame:
    df = prices[["ticker", "date", "close", "volume"]].copy()
    df["date"] = pd.to_datetime(df["date"])

    # Crypto trades every day and stocks do not. Keep only stock trading days, so
    # every asset has the same calendar and crypto's Monday includes its weekend.
    crypto = df["ticker"].map(is_crypto)
    df = df[~crypto | df["date"].isin(df.loc[~crypto, "date"])]
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    df["close_time"] = pd.to_datetime(
        [close_time(t, d.date()) for t, d in zip(df["ticker"], df["date"])], utc=True
    ).astype("datetime64[ns, UTC]")

    # Headlines, summarized per ticker and day
    h = headline_days(headlines, df)
    daily = h.groupby(["ticker", "date"])["sentiment"].agg(
        headline_count="size", avg_sentiment="mean", sentiment_spread="std",
        bullish_share=lambda s: (s > 0.15).mean(),
        bearish_share=lambda s: (s < -0.15).mean()).reset_index()
    df = df.merge(daily, on=["ticker", "date"], how="left")
    cols = ["headline_count", "avg_sentiment", "sentiment_spread", "bullish_share", "bearish_share"]
    df[cols] = df[cols].fillna(0.0)

    by = df.groupby("ticker")
    past_count = by["headline_count"].transform(lambda s: s.shift(1).rolling(5).mean())
    df["headline_velocity"] = (df["headline_count"] + 1) / (past_count + 1)
    df["sentiment_momentum"] = df["avg_sentiment"] - by["avg_sentiment"].transform(
        lambda s: s.shift(1).rolling(3).mean())
    df["sentiment_volatility"] = by["avg_sentiment"].transform(lambda s: s.rolling(5).std())

    df["sentiment_trend"] = by[["avg_sentiment", "headline_count"]].apply(
        sentiment_trend).reset_index(level=0, drop=True)
    # Stocks and crypto are kept apart here and in market_return below. Crypto's day
    # ends hours after the stock close, so mixing them would leak a little future.
    group = df["ticker"].map(is_crypto)
    for _, part in df.groupby(group):
        table = part.pivot(index="date", columns="ticker")
        filled = fill_from_similar(table["avg_sentiment"], table["headline_count"]).stack()
        df.loc[part.index, "sentiment_filled"] = filled.reindex(
            pd.MultiIndex.from_frame(part[["date", "ticker"]])).to_numpy()
    df["sentiment_rank"] = df.groupby(["date", group])["avg_sentiment"].rank(pct=True)

    # Prices
    df["return_1d"] = by["close"].pct_change() * 100
    df["return_3d"] = by["close"].pct_change(3) * 100
    df["return_5d"] = by["close"].pct_change(5) * 100
    df["volatility_5d"] = df.groupby("ticker")["return_1d"].transform(lambda s: s.rolling(5).std())
    df["volume_ratio"] = df["volume"] / by["volume"].transform(lambda s: s.rolling(5).mean())
    df["market_return"] = df.groupby(["date", group])["return_1d"].transform("mean")
    df["day_of_week"] = df["date"].dt.day_of_week

    # The answer we want to predict. It is empty for the newest day.
    df["next_return"] = df.groupby("ticker")["return_1d"].shift(-1)

    first_days = df.groupby("ticker").cumcount() < 6  # not enough history yet
    out = df.loc[~first_days, ["ticker", "date", *FEATURES, "next_return"]].copy()
    out["volume_ratio"] = out["volume_ratio"].fillna(1.0)
    return out.reset_index(drop=True)
