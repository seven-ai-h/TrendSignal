"""The language step: clean a headline, find which companies it is about, score its mood."""
import re

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from config import TICKERS

# Finance words that VADER's general word list misses or scores too weakly
FINANCE_WORDS = {
    "surge": 2.5, "surges": 2.5, "soar": 3.0, "soars": 3.0, "rally": 2.0,
    "breakthrough": 2.5, "record": 1.5, "beats": 2.0, "bullish": 3.0, "profit": 2.0,
    "upgrade": 1.5, "crash": -3.0, "crashes": -3.0, "plunge": -3.0, "plunges": -3.0,
    "slump": -2.5, "bearish": -3.0, "layoffs": -2.5, "lawsuit": -2.0, "sues": -2.0,
    "ban": -2.0, "recall": -2.0, "breach": -2.5, "outage": -2.0, "downgrade": -2.0,
    "antitrust": -2.0, "fraud": -3.0, "bankruptcy": -3.0, "vulnerability": -2.0,
}

_analyzer = SentimentIntensityAnalyzer()
_analyzer.lexicon.update(FINANCE_WORDS)
# A company's name must not have a mood. VADER counts "amazon" as a positive word.
for _info in TICKERS.values():
    for _word in _info["words"]:
        _analyzer.lexicon.pop(_word, None)


def clean(title: str) -> str:
    """Remove Hacker News extras such as 'Show HN:', '[pdf]' and '(2019)'."""
    title = re.sub(r"^(show|ask|tell|launch) hn:\s*", "", title, flags=re.I)
    title = re.sub(r"\[[^\]]*\]|\(\d{4}\)", " ", title)
    return re.sub(r"\s+", " ", title).strip()


def find_tickers(title: str) -> list[str]:
    """Match whole words only, so 'amd' does not match 'amdahl'."""
    words = set(re.findall(r"[a-z0-9]+", title.lower()))
    return [t for t, info in TICKERS.items() if words & set(info["words"])]


def score(title: str) -> float:
    """-1 is very negative, 0 is neutral, +1 is very positive."""
    return _analyzer.polarity_scores(title)["compound"]
