"""Load real prices (Yahoo Finance) and headlines (Hacker News) into PostgreSQL."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import HISTORY_DAYS, TICKERS, close_time
from database import create_tables, get_engine, log_load, read, upsert
from nlp import clean, find_tickers, score

PRICES_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
HEADLINES_URL = "https://hn.algolia.com/api/v1/search_by_date"
MAX_HITS = 1000  # the search API never returns more than this per query

http = requests.Session()
http.headers["User-Agent"] = "Mozilla/5.0"
http.mount("https://", HTTPAdapter(max_retries=Retry(
    total=4, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])))


# ── Prices ───────────────────────────────────────────────────────────────────
def parse_prices(ticker: str, payload: dict, now: datetime) -> list[dict]:
    result = payload["chart"]["result"][0]
    zone = ZoneInfo(result["meta"]["exchangeTimezoneName"])
    quote = result["indicators"]["quote"][0]
    adjusted = result["indicators"]["adjclose"][0]["adjclose"]

    rows = {}
    for i, stamp in enumerate(result["timestamp"]):
        day = datetime.fromtimestamp(stamp, zone).date()
        # Skip gaps, and skip today's price while the market is still open.
        if adjusted[i] is None or close_time(ticker, day) > now:
            continue
        rows[day] = {"ticker": ticker, "date": day, "open": quote["open"][i],
                     "high": quote["high"][i], "low": quote["low"][i],
                     "close": adjusted[i], "volume": quote["volume"][i]}
    return list(rows.values())


def load_prices() -> int:
    """Reload the full price history every time.

    A stock split changes every old adjusted price, so adding only the newest
    days would leave a fake jump in the data. The full history is small.
    """
    now = datetime.now(timezone.utc)
    rows = []
    for ticker in TICKERS:
        response = http.get(PRICES_URL.format(ticker=ticker), timeout=30, params={
            "interval": "1d",
            "period1": int((now - timedelta(days=HISTORY_DAYS)).timestamp()),
            "period2": int(now.timestamp())})
        response.raise_for_status()
        rows += parse_prices(ticker, response.json(), now)
    with get_engine().begin() as conn:
        upsert(conn, "prices", rows, ["ticker", "date"])
        log_load(conn, "prices", len(rows))
    return len(rows)


# ── Headlines ────────────────────────────────────────────────────────────────
def search_headlines(word: str, start: int, end: int) -> list[dict]:
    """All stories with `word` in the title between two unix times."""
    response = http.get(HEADLINES_URL, timeout=30, params={
        "query": word, "tags": "story", "hitsPerPage": MAX_HITS,
        "restrictSearchableAttributes": "title", "typoTolerance": "false",
        "numericFilters": f"created_at_i>={start},created_at_i<{end}"})
    response.raise_for_status()
    data = response.json()
    if data["nbHits"] > MAX_HITS and end - start > 3600:
        middle = (start + end) // 2  # too many for one answer: split the period
        return search_headlines(word, start, middle) + search_headlines(word, middle, end)
    return data["hits"]


def process_headline(hit: dict) -> list[dict]:
    """Run the NLP step on one story. Returns one row per company it mentions."""
    title = clean(hit.get("title") or "")
    mood = score(title)
    return [{"hn_id": int(hit["objectID"]), "ticker": ticker, "title": title,
             "url": hit.get("url"), "sentiment": mood,
             "created_at": datetime.fromtimestamp(hit["created_at_i"], timezone.utc)}
            for ticker in find_tickers(title)]


def load_headlines() -> int:
    """Load only what is new: start two days before the newest stored headline.

    An empty table loads the full history. The two-day overlap picks up late
    arrivals, and the upsert keeps the overlap from creating duplicates.
    """
    now = datetime.now(timezone.utc)
    newest = read("SELECT MAX(created_at) AS t FROM headlines")["t"].iloc[0]
    start = (now - timedelta(days=HISTORY_DAYS) if newest is None or newest != newest
             else newest - timedelta(days=2))
    month = 30 * 24 * 3600
    end = int(now.timestamp())
    searches = [(word, begin, min(begin + month, end))
                for info in TICKERS.values() for word in info["words"]
                for begin in range(int(start.timestamp()), end, month)]
    with ThreadPoolExecutor(4) as pool:
        results = pool.map(lambda search: search_headlines(*search), searches)
        # A story found by two words is kept once.
        hits = {hit["objectID"]: hit for result in results for hit in result}
    rows = [row for hit in hits.values() for row in process_headline(hit)]
    with get_engine().begin() as conn:
        upsert(conn, "headlines", rows, ["hn_id", "ticker"])
        log_load(conn, "headlines", len(rows))
    return len(rows)


# ── Quality checks ───────────────────────────────────────────────────────────
def check_data():
    """Stop the pipeline when the data looks wrong, before any model sees it."""
    problems = []
    prices = read("""SELECT ticker, MAX(date) AS last_day, MIN(close) AS lowest,
                            COUNT(*) AS days FROM prices GROUP BY ticker""").set_index("ticker")
    today = datetime.now(timezone.utc).date()
    for ticker in TICKERS:
        if ticker not in prices.index:
            problems.append(f"{ticker}: no prices")
            continue
        row = prices.loc[ticker]
        if (today - row["last_day"]).days > 5:
            problems.append(f"{ticker}: newest price is from {row['last_day']}")
        if row["lowest"] <= 0:
            problems.append(f"{ticker}: has a price of zero or less")
        if row["days"] < 500:
            problems.append(f"{ticker}: only {row['days']} days of prices")
    recent = read("SELECT COUNT(*) AS n FROM headlines WHERE created_at > now() - INTERVAL '3 days'")
    if recent["n"].iloc[0] == 0:
        problems.append("no headlines in the last 3 days")
    if problems:
        raise ValueError("Data checks failed: " + "; ".join(problems))


if __name__ == "__main__":
    create_tables()
    print("price rows:", load_prices())
    print("headline rows:", load_headlines())
    check_data()
    print("data checks passed")
