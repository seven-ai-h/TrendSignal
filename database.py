"""PostgreSQL tables and the small helpers that read and write them."""
import os
import sys

import pandas as pd
from sqlalchemy import create_engine, make_url, text

from config import DATABASE_URL

SCHEMA = """
CREATE TABLE IF NOT EXISTS prices (
    ticker TEXT NOT NULL,
    date   DATE NOT NULL,
    open   DOUBLE PRECISION,
    high   DOUBLE PRECISION,
    low    DOUBLE PRECISION,
    close  DOUBLE PRECISION NOT NULL,   -- adjusted for splits and dividends
    volume DOUBLE PRECISION,
    PRIMARY KEY (ticker, date)
);
CREATE TABLE IF NOT EXISTS headlines (
    hn_id      BIGINT NOT NULL,         -- Hacker News story id
    ticker     TEXT NOT NULL,
    title      TEXT NOT NULL,
    url        TEXT,
    created_at TIMESTAMPTZ NOT NULL,
    sentiment  DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (hn_id, ticker)         -- one story can mention two companies
);
CREATE TABLE IF NOT EXISTS predictions (
    kind             TEXT NOT NULL,     -- 'backtest' or 'live'
    model            TEXT NOT NULL,
    ticker           TEXT NOT NULL,
    date             DATE NOT NULL,     -- made after this day's close
    predicted_return DOUBLE PRECISION NOT NULL,
    actual_return    DOUBLE PRECISION,  -- next trading day's return, once known
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (kind, model, ticker, date)
);
CREATE TABLE IF NOT EXISTS reasons (        -- why the models said what they said
    ticker       TEXT NOT NULL,
    date         DATE NOT NULL,
    feature      TEXT NOT NULL,
    value        DOUBLE PRECISION,
    contribution DOUBLE PRECISION,       -- percent added to the predicted return
    PRIMARY KEY (ticker, date, feature)
);
CREATE TABLE IF NOT EXISTS feature_tests (  -- does each part of the project help?
    feature_set   TEXT NOT NULL,
    model         TEXT NOT NULL,
    correlation   DOUBLE PRECISION,
    correlation_low  DOUBLE PRECISION,
    correlation_high DOUBLE PRECISION,
    accuracy      DOUBLE PRECISION,
    accuracy_low  DOUBLE PRECISION,
    accuracy_high DOUBLE PRECISION,
    rmse          DOUBLE PRECISION,
    total_return  DOUBLE PRECISION,
    sharpe        DOUBLE PRECISION,
    max_drawdown  DOUBLE PRECISION,
    predictions   INTEGER,
    PRIMARY KEY (feature_set, model)
);
CREATE TABLE IF NOT EXISTS load_log (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source      TEXT NOT NULL,
    rows_loaded INTEGER NOT NULL,
    loaded_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""

# Tables the dashboard shows. `python database.py export` saves them in data/.
EXPORTS = {
    "predictions": "SELECT * FROM predictions ORDER BY kind, model, date, ticker",
    "reasons": "SELECT * FROM reasons WHERE date = (SELECT MAX(date) FROM reasons)",
    "feature_tests": "SELECT * FROM feature_tests ORDER BY feature_set, model",
    "load_log": "SELECT * FROM load_log ORDER BY id DESC LIMIT 60",
    "headlines": """
        SELECT ticker, created_at, sentiment, title, url
        FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY created_at DESC) AS n
              FROM headlines) ranked
        WHERE n <= 10 ORDER BY ticker, created_at DESC""",
    "coverage": """
        SELECT p.ticker, p.price_days, p.first_day, p.last_day,
               COALESCE(h.headlines, 0) AS headlines
        FROM (SELECT ticker, COUNT(*) AS price_days, MIN(date) AS first_day,
                     MAX(date) AS last_day FROM prices GROUP BY ticker) p
        LEFT JOIN (SELECT ticker, COUNT(*) AS headlines
                   FROM headlines GROUP BY ticker) h USING (ticker)
        ORDER BY p.ticker""",
}


def get_engine():
    if not DATABASE_URL:
        raise RuntimeError("Set DATABASE_URL to your PostgreSQL address first.")
    url = make_url(DATABASE_URL).set(drivername="postgresql+psycopg2")
    # Send rows in batches. One round trip per row is very slow on a hosted database.
    return create_engine(url, pool_pre_ping=True,
                         executemany_mode="values_plus_batch", executemany_batch_page_size=1000)


def create_tables():
    with get_engine().begin() as conn:
        conn.execute(text(SCHEMA))


def read(sql: str, **params) -> pd.DataFrame:
    with get_engine().connect() as conn:
        return pd.read_sql(text(sql), conn, params=params)


def upsert(conn, table: str, rows: list[dict], keys: list[str], update: bool = True):
    """Insert rows. If a row with the same key exists, update it (or leave it alone).

    This is what makes every load safe to run twice.
    """
    if not rows:
        return
    cols = list(rows[0])
    changes = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols if c not in keys)
    action = f"DO UPDATE SET {changes}" if update else "DO NOTHING"
    conn.execute(text(
        f"INSERT INTO {table} ({', '.join(cols)}) "
        f"VALUES ({', '.join(':' + c for c in cols)}) "
        f"ON CONFLICT ({', '.join(keys)}) {action}"), rows)


def load(name: str) -> pd.DataFrame:
    """One dashboard table: live from PostgreSQL, or from data/ if there is no database."""
    if DATABASE_URL:
        return read(EXPORTS[name])
    return pd.read_csv(f"data/{name}.csv")


def log_load(conn, source: str, rows_loaded: int):
    conn.execute(text("INSERT INTO load_log (source, rows_loaded) VALUES (:s, :n)"),
                 {"s": source, "n": rows_loaded})


def export(folder: str = "data"):
    os.makedirs(folder, exist_ok=True)
    for name, sql in EXPORTS.items():
        read(sql).to_csv(f"{folder}/{name}.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    if sys.argv[1:] == ["export"]:
        export()
    else:
        create_tables()
