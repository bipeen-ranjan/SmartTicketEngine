import json
import time
import base64
import secrets
from pathlib import Path
from typing import Any, Dict, List

from src.config import METADATA_FILE, HISTORY_FILE, ADMIN_NAME


def generate_short_id(n: int = 9) -> str:
    """Generate a URL-safe short ticket ID (e.g., 'ab12cd34e')."""
    token = base64.urlsafe_b64encode(secrets.token_bytes(n)).decode("utf-8")
    return token.rstrip("=").lower()[:n]


def _read_json(path: Path) -> List[Dict[str, Any]]:
    """Safely read a JSON list from disk. Returns [] if missing or unreadable."""
    if not path.exists():
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def _write_json(path: Path, data: List[Dict[str, Any]]) -> None:
    """Write a JSON list cleanly with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# ---------------- KB Metadata ----------------
def load_metadata() -> List[Dict[str, Any]]:
    return _read_json(METADATA_FILE)


def save_metadata(metadata: List[Dict[str, Any]]) -> None:
    _write_json(METADATA_FILE, metadata)


# ---------------- Conversation History ----------------
def load_history() -> List[Dict[str, Any]]:
    return _read_json(HISTORY_FILE)


def save_history(history: List[Dict[str, Any]]) -> None:
    _write_json(HISTORY_FILE, history)


def append_ticket(record: Dict[str, Any]) -> None:
    """Add a new analyzed ticket record to conversation_history.json."""
    history = load_history()
    history.append(record)
    save_history(history)


# ---------------- Admin Actions ----------------
def update_ticket_status(ticket_id: str, status: str) -> bool:
    """Set ticket_status to 'Open' or 'Closed'. Returns True if found."""
    history = load_history()
    for record in history:
        if record.get("ticket_id") == ticket_id:
            record["ticket_status"] = status
            record["updated_at"] = time.time()
            save_history(history)
            return True
    return False


def fill_knowledge_gap(
    ticket_id: str, kb_text: str, filled_by: str = ADMIN_NAME
) -> bool:
    """Save an admin's Knowledge Gap Fill text with audit metadata."""
    history = load_history()
    for record in history:
        if record.get("ticket_id") == ticket_id:
            if not isinstance(record.get("knowledge_gap"), dict):
                record["knowledge_gap"] = {}
            record["knowledge_gap"]["kb_fill_text"] = kb_text.strip()
            record["knowledge_gap"]["filled_by"] = filled_by
            record["knowledge_gap"]["filled_at"] = time.time()
            record["updated_at"] = time.time()
            save_history(history)
            return True
    return False


def get_matching_gap_fills(topics: List[str], limit: int = 3) -> List[Dict[str, str]]:
    """Return previously filled KB gap texts whose topics overlap with `topics`."""
    topic_set = set(topics)
    overlays: List[Dict[str, str]] = []

    for record in load_history():
        kg = record.get("knowledge_gap", {})
        if isinstance(kg, dict) and kg.get("kb_fill_text"):
            record_topics = set(record.get("topics", []))
            if record_topics.intersection(topic_set):
                overlays.append(
                    {
                        "ticket_id": str(record.get("ticket_id", "")),
                        "text": kg["kb_fill_text"],
                    }
                )
        if len(overlays) >= limit:
            break

    return overlays