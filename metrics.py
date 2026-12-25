"""How good are the predictions? Used by training and by the dashboard."""
import numpy as np
import pandas as pd

COST = 0.05  # percent paid each time a position is opened or closed


def direction_accuracy(df: pd.DataFrame) -> float:
    return ((df["predicted_return"] > 0) == (df["actual_return"] > 0)).mean() * 100


def accuracy_range(df: pd.DataFrame, rounds: int = 1000) -> tuple[float, float]:
    """95% range for direction accuracy.

    Whole days are resampled, not single predictions, because the assets move
    together and ten predictions on one day are not ten independent tests.
    """
    right = (df["predicted_return"] > 0) == (df["actual_return"] > 0)
    days = right.groupby(df["date"]).agg(["sum", "count"]).to_numpy()
    picks = np.random.default_rng(42).integers(0, len(days), (rounds, len(days)))
    totals = days[picks].sum(axis=1)
    low, high = np.percentile(totals[:, 0] / totals[:, 1] * 100, [2.5, 97.5])
    return low, high


def correlation(df: pd.DataFrame) -> float:
    """Do higher predictions go with higher real returns? 0 is no skill, 1 is perfect."""
    x, y = df["predicted_return"], df["actual_return"]
    return x.corr(y) if x.std() > 1e-9 else 0.0


def correlation_range(df: pd.DataFrame, rounds: int = 1000) -> tuple[float, float]:
    """95% range for correlation, also resampling whole days."""
    x, y = df["predicted_return"], df["actual_return"]
    parts = pd.DataFrame({"n": 1.0, "x": x, "y": y, "xx": x * x, "yy": y * y, "xy": x * y})
    days = parts.groupby(df["date"]).sum().to_numpy()
    picks = np.random.default_rng(42).integers(0, len(days), (rounds, len(days)))
    n, x, y, xx, yy, xy = days[picks].sum(axis=1).T
    spread = np.sqrt((n * xx - x ** 2) * (n * yy - y ** 2))
    low, high = np.percentile((n * xy - x * y) / spread, [2.5, 97.5])
    return low, high


def daily_returns(df: pd.DataFrame) -> pd.Series:
    """Hold an asset on days with a positive prediction, otherwise hold cash."""
    held = df.pivot(index="date", columns="ticker", values="predicted_return").gt(0).astype(float)
    actual = df.pivot(index="date", columns="ticker", values="actual_return").fillna(0.0)
    trades = held.diff().abs().fillna(held)
    return (held * actual - trades * COST).mean(axis=1)


def growth(returns: pd.Series) -> pd.Series:
    """Value over time of $100."""
    return 100 * (1 + returns / 100).cumprod()


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for name, df in results.groupby("model"):
        error = df["predicted_return"] - df["actual_return"]
        returns = daily_returns(df)
        value = growth(returns)
        low, high = accuracy_range(df)
        corr_low, corr_high = correlation_range(df)
        rows[name] = {
            "correlation": correlation(df), "correlation_low": corr_low,
            "correlation_high": corr_high,
            "accuracy": direction_accuracy(df), "accuracy_low": low, "accuracy_high": high,
            "rmse": np.sqrt((error ** 2).mean()),
            "total_return": value.iloc[-1] - 100,
            "sharpe": returns.mean() / returns.std() * np.sqrt(252) if returns.std() else 0.0,
            "max_drawdown": (1 - value / value.cummax().clip(lower=100)).max() * 100,
            "predictions": len(df)}
    return pd.DataFrame(rows).T
