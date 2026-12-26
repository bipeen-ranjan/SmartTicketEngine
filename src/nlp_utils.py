import re
from typing import List, Tuple

try:
    from textblob import TextBlob
    SENTIMENT_AVAILABLE = True
except ImportError:
    SENTIMENT_AVAILABLE = False

try:
    from langdetect import detect
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False

TOPIC_PATTERNS = {
    "Login Issue": r"\b(login|sign in|password|authenticate|access|session token)\b",
    "Payment": r"\b(payment|billing|invoice|charge|refund)\b",
    "Technical": r"\b(bug|error|crash|issue|problem|not working|500|timeout)\b",
    "Account": r"\b(account|profile|settings|delete|close)\b",
    "Feature Request": r"\b(feature|request|suggest|add|improve)\b",
    "Refund": r"\b(refund|money back|cancel|return)\b",
    "Network": r"\b(latency|firewall|ping|route|network|load balancer)\b",
    "Server": r"\b(server|database|api|down|outage|connectionrefused)\b",
}


def detect_sentiment(text: str) -> Tuple[str, float]:
    """Return (label, polarity) where label is Positive, Neutral, or Negative."""
    if not SENTIMENT_AVAILABLE or not text.strip():
        return "Neutral", 0.0
    try:
        polarity = TextBlob(text).sentiment.polarity
        if polarity > 0.1:
            return "Positive", round(polarity, 3)
        if polarity < -0.1:
            return "Negative", round(polarity, 3)
        return "Neutral", round(polarity, 3)
    except Exception:
        return "Neutral", 0.0


def detect_language(text: str) -> str:
    """Detect ISO language code (e.g., 'en', 'de'). Defaults to 'en'."""
    if not LANGDETECT_AVAILABLE or not text.strip():
        return "en"
    try:
        return detect(text)
    except Exception:
        return "en"


def extract_topics(text: str) -> List[str]:
    """Match regex patterns to assign topic tags to a ticket."""
    text_lower = text.lower()
    matched = [
        topic
        for topic, pattern in TOPIC_PATTERNS.items()
        if re.search(pattern, text_lower)
    ]
    return matched if matched else ["General"]


def adjust_priority_by_sentiment(
    base_priority: str, sentiment: str, polarity: float
) -> str:
    """Boost ticket priority one tier when sentiment is strongly negative."""
    if sentiment == "Negative" and polarity < -0.3:
        upgrade_map = {"Low": "Medium", "Medium": "High", "High": "High"}
        return upgrade_map.get(base_priority, base_priority)
    return base_priority