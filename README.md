# TrendSignal

Can the mood of tech headlines help predict the next day's price move?

TrendSignal is a daily data pipeline and a fair test of that question. It loads real prices and
headlines for 8 stocks and 2 cryptocurrencies into PostgreSQL, scores every headline, predicts the
next trading day's return with three models, and shows the results in a dashboard.

**Short answer: not measurably, so far.** On the final test year (December 2025 to December 2026), no
model clearly beat a simple baseline, and leaving the headlines out did not make the models clearly worse.

| Model | Right direction | 95% range | Correlation | Return after costs |
| --- | --- | --- | --- | --- |
| Baseline (average past return) | 49.2% | 46.0% to 52.7% | -0.09 | +1.8% |
| LSTM | 51.5% | 49.3% to 53.8% | +0.06 | +15.8% |
| Random Forest | 49.2% | 46.3% to 52.2% | +0.06 | -1.5% |
| Support Vector | 49.4% | 47.0% to 51.6% | -0.01 | +5.3% |

[notebook.ipynb](notebook.ipynb) walks through every step with real output, including how these
three models were chosen from eight candidates.

## How it works

```
Yahoo Finance ──> load_prices ────┐
                                  ├──> check_data ──> train_and_predict ──> dashboard
Hacker News ────> load_headlines ─┘
                  (with NLP)              all data is kept in PostgreSQL
```

1. **Collect.** Prices are reloaded in full each day, because a stock split changes old adjusted
   prices. Headlines load only what is new. Each headline is cleaned, matched to companies and scored.
2. **Check.** The run stops if prices are missing, old or impossible, or if headlines stopped arriving.
3. **Score.** Sentiment becomes a time series average, and collaborative filtering fills in tickers
   that have few headlines. Together with prices this makes 18 features per ticker per day.
4. **Predict.** Each test month is predicted by models trained only on earlier days. Then the models
   predict the next trading day. Those live predictions are saved once and never changed.

## Files

| File | Job |
| --- | --- |
| `config.py` | The assets we track and when each market closes |
| `database.py` | PostgreSQL tables, and reading and writing them |
| `collect.py` | Load prices and headlines, and check them |
| `nlp.py` | Clean a headline, find its companies, score its mood |
| `features.py` | Turn prices and headlines into 18 features |
| `models.py` | The candidate models and the three chosen ones |
| `train.py` | Test the models month by month, then predict tomorrow |
| `metrics.py` | Accuracy, correlation and backtest scores |
| `dashboard.py` | The Streamlit dashboard |
| `notebook.ipynb` | The whole project, step by step |
| `test_trendsignal.py` | Tests, mostly that nothing sees the future |
| `dags/` | The daily Airflow job |
| `data/` | A snapshot of the results, so the dashboard opens without a database |

## Run it

**Just the dashboard**, with the saved results:

```bash
pip install -r requirements.txt
streamlit run dashboard.py
```

**Everything**, with PostgreSQL and Airflow in Docker:

```bash
docker compose up --build        # Airflow opens at http://localhost:8080
```

**Step by step**, with your own PostgreSQL address in `DATABASE_URL`:

```bash
pip install -r requirements-pipeline.txt
python collect.py                # the first load takes a few minutes
python train.py                  # test the models and predict the next day
python train.py compare          # test with and without the headline features
pytest
```

## Daily run and online dashboard

The Airflow job runs at noon UTC, Tuesday to Saturday, which is before US markets open.
`.github/workflows/daily.yml` runs the same job on GitHub, so no computer has to stay on. To turn it on:

1. Create a free hosted PostgreSQL database and copy its address.
2. In the GitHub repository settings, add it as an Actions secret named `DATABASE_URL`.
3. On Streamlit Community Cloud, deploy `dashboard.py` and add the same `DATABASE_URL` secret.

## Limits

- The ten assets were picked by hand today, and most are known winners, which flatters buying them.
- The backtest assumes trades at the closing price.
- Sentiment comes from a word list, so it misses context and sarcasm.
- This is a learning project, not financial advice.
