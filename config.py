"""What we track, and the few settings the rest of the project shares."""
import os
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

# ticker -> company name and the words that count as "a headline about it"
TICKERS = {
    "NVDA":    {"name": "NVIDIA",    "words": ["nvidia", "geforce"]},
    "MSFT":    {"name": "Microsoft", "words": ["microsoft", "azure"]},
    "GOOGL":   {"name": "Alphabet",  "words": ["google", "waymo"]},
    "AAPL":    {"name": "Apple",     "words": ["apple", "iphone"]},
    "META":    {"name": "Meta",      "words": ["facebook", "instagram", "whatsapp", "zuckerberg"]},
    "AMZN":    {"name": "Amazon",    "words": ["amazon", "aws"]},
    "TSLA":    {"name": "Tesla",     "words": ["tesla", "cybertruck"]},
    "AMD":     {"name": "AMD",       "words": ["amd", "ryzen"]},
    "BTC-USD": {"name": "Bitcoin",   "words": ["bitcoin"]},
    "ETH-USD": {"name": "Ethereum",  "words": ["ethereum"]},
}

HISTORY_DAYS = 5 * 365
DATABASE_URL = os.getenv("DATABASE_URL")


def is_crypto(ticker: str) -> bool:
    return ticker.endswith("-USD")


def close_time(ticker: str, day: date) -> datetime:
    """The moment a daily price becomes final, in UTC.

    Stocks close at 4 PM New York time. Yahoo's crypto days end at midnight UTC.
    Everything that must not "see the future" is checked against this time.
    """
    if is_crypto(ticker):
        return datetime.combine(day + timedelta(days=1), time(0), timezone.utc)
    return datetime.combine(day, time(16), ZoneInfo("America/New_York")).astimezone(timezone.utc)
