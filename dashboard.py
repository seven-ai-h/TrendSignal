"""The dashboard. It only reads saved results, so it opens fast and never trains a model."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import TICKERS
from database import DATABASE_URL, load
from features import FEATURES
from metrics import COST, daily_returns, growth, summarize

BLUE, GREEN, VIOLET, GRAY = "#2a78d6", "#1baf7a", "#4a3aa7", "#898781"
SIGNAL_LEVEL = 0.15  # percent: smaller predictions are a HOLD
NAMES = {t: info["name"] for t, info in TICKERS.items()}

st.set_page_config(page_title="TrendSignal", layout="wide")


@st.cache_data(ttl=3600)
def table(name):
    df = load(name)
    for column in ("date", "created_at", "loaded_at"):
        if column in df:
            df[column] = pd.to_datetime(df[column], utc=column != "date")
    return df


def style(fig, height, y_title=None, x_title=None):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), yaxis_title=y_title,
                      xaxis_title=x_title, plot_bgcolor="#ffffff", paper_bgcolor="#ffffff",
                      legend=dict(orientation="h", y=1.12))
    fig.update_xaxes(gridcolor="#e1e0d9", zerolinecolor="#c9c8c1")
    fig.update_yaxes(gridcolor="#e1e0d9", zerolinecolor="#c9c8c1")
    return fig


def score_table(df):
    out = pd.DataFrame({
        "Correlation": df["correlation"].map("{:+.3f}".format),
        "Right direction": df["accuracy"].map("{:.1f}%".format),
        "95% range": [f"{a:.1f}% to {b:.1f}%" for a, b in zip(df["accuracy_low"], df["accuracy_high"])],
        "RMSE": df["rmse"].map("{:.3f}".format),
        "Total return": df["total_return"].map("{:+.1f}%".format),
        "Sharpe": df["sharpe"].map("{:.2f}".format),
        "Largest drop": df["max_drawdown"].map("{:.1f}%".format)})
    return out


predictions = table("predictions")
backtest = predictions[predictions["kind"] == "backtest"]
live = predictions[predictions["kind"] == "live"]
if backtest.empty:
    st.info("No results yet. Run the pipeline first.")
    st.stop()

chosen = sorted(set(backtest["model"]) - {"Baseline"})
COLORS = {"Baseline": GRAY, **dict(zip(chosen, [BLUE, GREEN, VIOLET]))}

st.title("TrendSignal")
st.write("Can the mood of tech headlines help predict the next day's price move? "
         "Real prices, real headlines, and results reported as they are.")
signals_tab, results_tab, news_tab, data_tab = st.tabs(
    ["Today's signals", "Model results", "Does the news help?", "Data"])

with signals_tab:
    newest = live["date"].max()
    today = live[(live["date"] == newest) & (live["model"] != "Baseline")]
    wide = today.pivot(index="ticker", columns="model", values="predicted_return")
    wide.insert(0, "Average", wide.mean(axis=1))
    wide = wide.sort_values("Average", ascending=False)
    signal = wide["Average"].map(
        lambda v: "BUY" if v > SIGNAL_LEVEL else "SELL" if v < -SIGNAL_LEVEL else "HOLD")
    st.subheader(f"Predictions made after the {newest:%B %d, %Y} close")
    st.caption(f"Predicted return for the next trading day. The signal uses the average of the "
               f"three models: above +{SIGNAL_LEVEL}% is BUY, below -{SIGNAL_LEVEL}% is SELL.")
    shown = wide.map("{:+.2f}%".format)
    shown.insert(0, "Signal", signal)
    shown.insert(0, "Asset", shown.index.map(NAMES))
    st.dataframe(shown, hide_index=True, width="stretch")

    st.subheader("Why?")
    ticker = st.selectbox("Asset", list(wide.index), format_func=NAMES.get)
    reasons = table("reasons")
    reasons = reasons[(reasons["ticker"] == ticker) & (reasons["date"] == reasons["date"].max())]
    top = reasons.loc[reasons["contribution"].abs().sort_values().index].tail(6)
    pad = top["contribution"].abs().max() * 0.35  # room for the labels
    left, right = st.columns(2)
    with left:
        st.caption("What moved the average prediction the most, in percentage points")
        st.plotly_chart(style(go.Figure(go.Bar(
            x=top["contribution"], y=top["feature"].map(FEATURES), orientation="h",
            marker_color=BLUE, width=0.6, text=top["contribution"].map("{:+.2f}".format),
            textposition="outside", cliponaxis=False, customdata=top["value"],
            hovertemplate="%{y}<br>value %{customdata:.2f}<br>effect %{x:+.3f}<extra></extra>",
        )), 300).update_xaxes(range=[min(0, top["contribution"].min()) - pad,
                                    max(0, top["contribution"].max()) + pad]), width="stretch")
    with right:
        st.caption("Newest headlines, scored from -1 (negative) to +1 (positive)")
        news = table("headlines")
        news = news[news["ticker"] == ticker].head(7)
        st.dataframe(news[["created_at", "sentiment", "title"]], hide_index=True, width="stretch",
                     column_config={"created_at": st.column_config.DatetimeColumn("Posted (UTC)", format="MMM D, HH:mm"),
                                    "sentiment": st.column_config.NumberColumn("Mood", format="%+.2f"),
                                    "title": "Headline"})

    done = live.dropna(subset=["actual_return"])
    st.subheader("Live track record")
    if done["date"].nunique() < 20:
        st.write(f"{done['date'].nunique()} finished trading days so far. Scores appear after 20, "
                 "because fewer days would mostly show luck.")
    else:
        st.dataframe(score_table(summarize(done)), width="stretch")
    st.caption("This is a learning project, not financial advice.")

with results_tab:
    first, last = backtest["date"].min(), backtest["date"].max()
    st.subheader(f"Tested on {first:%B %Y} to {last:%B %Y}")
    st.write("Each month, the models were trained only on earlier days and then predicted that month.")
    scores = summarize(backtest).loc[list(COLORS)]
    st.dataframe(score_table(scores), width="stretch")
    st.caption("Correlation compares predicted with actual returns: 0 is no skill, 1 is perfect. "
               "Baseline always predicts the average past return, so it is the score to beat. "
               "The 95% range shows how much accuracy could differ by luck.")
    st.subheader("Growth of $100")
    fig = go.Figure()
    for model, color in COLORS.items():
        value = growth(daily_returns(backtest[backtest["model"] == model]))
        fig.add_scatter(x=value.index, y=value, name=model, mode="lines",
                        line=dict(color=color, width=2, dash="dash" if model == "Baseline" else None),
                        hovertemplate="$%{y:.1f}")
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(style(fig, 380), width="stretch")
    st.caption(f"Holds an asset only when its predicted return is positive. Every buy or sell costs "
               f"{COST}%. It assumes trades happen at the closing price, which is a simplification.")

with news_tab:
    st.subheader("Same test, with and without the headline features")
    tests = table("feature_tests")
    if tests.empty:
        st.info("Run `python train.py compare` to fill this in.")
    else:
        order = ["Prices only", "Prices + headlines", "Prices + headlines + scoring"]
        st.write("If the headlines helped, accuracy would rise from left to right by more than "
                 "the 95% ranges shown as thin lines.")
        fig = go.Figure()
        for model in chosen:
            part = tests[tests["model"] == model].set_index("feature_set").loc[order]
            fig.add_scatter(x=part.index, y=part["accuracy"], name=model, mode="markers",
                            marker=dict(color=COLORS[model], size=11),
                            error_y=dict(type="data", symmetric=False, thickness=1.5, width=0,
                                         array=part["accuracy_high"] - part["accuracy"],
                                         arrayminus=part["accuracy"] - part["accuracy_low"]),
                            hovertemplate="%{y:.1f}%")
        fig.add_hline(y=tests.loc[tests["model"] == "Baseline", "accuracy"].iloc[0],
                      line=dict(color=GRAY, dash="dash"), annotation_text="Baseline")
        fig.update_layout(scattermode="group")
        st.plotly_chart(style(fig, 380, "Right direction (%)").update_yaxes(range=[40, 60]), width="stretch")
        st.caption('"Scoring" adds the time series trend and the collaborative filtering estimate.')
        full = tests[tests["model"] != "Baseline"].copy()
        full["feature_set"] = pd.Categorical(full["feature_set"], order, ordered=True)
        full = full.sort_values(["model", "feature_set"])
        st.dataframe(score_table(full).set_axis(
            pd.MultiIndex.from_frame(full[["model", "feature_set"]], names=["Model", "Features"])),
            width="stretch")

with data_tab:
    loads = table("load_log")
    coverage = table("coverage")
    for column, source in zip(st.columns(2), ["prices", "headlines"]):
        newest_load = loads[loads["source"] == source].sort_values("loaded_at").iloc[-1]
        column.metric(f"Last {source} load", f"{newest_load['rows_loaded']:,} rows")
        column.caption(f"{newest_load['loaded_at']:%b %d, %Y %H:%M} UTC")
    if not DATABASE_URL:
        st.caption("Showing the snapshot saved in data/, because no database is connected.")
    coverage.insert(1, "asset", coverage["ticker"].map(NAMES))
    st.dataframe(coverage.set_axis(["Ticker", "Asset", "Days of prices", "First day", "Last day",
                                    "Headlines"], axis=1), hide_index=True, width="stretch")
    st.caption("Prices: Yahoo Finance daily bars. Headlines: Hacker News stories, through its public search API.")
