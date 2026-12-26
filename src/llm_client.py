import json
import re
from typing import List, Optional, Tuple

import requests

from src.config import DEFAULT_LLM_MODEL

OLLAMA_BASE_URL = "http://localhost:11434"


def get_available_models() -> List[str]:
    """Return locally installed Ollama models via HTTP API, or a fallback default."""
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        if resp.status_code == 200:
            models = [m["name"] for m in resp.json().get("models", []) if m.get("name")]
            if models:
                return models
    except requests.RequestException:
        pass
    return [DEFAULT_LLM_MODEL]


def build_support_prompt(
    subject: str,
    body: str,
    retrieved_context: str,
    sentiment: str,
    polarity: float,
    topics: List[str],
) -> str:
    """Build a strict JSON-output prompt for the support agent LLM."""
    return (
        "You are a senior customer support engineer. Review the retrieved KB answers "
        "and draft a clear, helpful customer reply.\n"
        "Use the retrieved KB answers as primary guidance; if multiple apply, synthesize them clearly.\n"
        "If any KB_Gap_Fill entries are present, treat them as authoritative updates.\n"
        "Classify the ticket priority and assign a short practical category for routing.\n\n"
        "Output ONLY valid JSON (no extra prose before or after):\n"
        "{\n"
        '  "priority": "High" | "Medium" | "Low",\n'
        '  "category": "short-category",\n'
        '  "reply": "final customer-ready answer"\n'
        "}\n\n"
        "### Retrieved Knowledge ###\n"
        f"{retrieved_context}\n\n"
        "### New Ticket ###\n"
        f"Subject: {subject}\n"
        f"Body: {body}\n"
        f"Detected Sentiment: {sentiment} ({polarity:.2f})\n"
        f"Topics: {', '.join(topics)}\n\n"
        "Constraints:\n"
        "- Keep the reply specific to the ticket.\n"
        "- If key info is missing, politely ask for exact details (steps, screenshots, timestamps).\n"
        "- Do not invent company policies; stick to the retrieved KB content where possible.\n"
    )


def query_ollama(model: str, prompt: str, timeout: int = 90) -> str:
    """Send a prompt to the local Ollama HTTP API and return the response text."""
    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "format": "json",
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return str(data.get("response", "")).strip()
    except requests.ConnectionError:
        return "[ERROR] Cannot connect to Ollama at http://localhost:11434. Make sure the Ollama app is running."
    except requests.Timeout:
        return "[ERROR] Ollama request timed out."
    except requests.RequestException as exc:
        return f"[ERROR] Ollama API error: {exc}"


def parse_llm_response(raw_text: str) -> Tuple[Optional[str], Optional[str], str]:
    """
    Extract (priority, reply, category) from an LLM response.
    Handles pure JSON, JSON embedded inside prose/markdown, or key: value lines.
    """
    priority: Optional[str] = None
    reply: Optional[str] = None
    category: str = "General"

    try:
        data = json.loads(raw_text)
        if isinstance(data, dict):
            return (
                data.get("priority"),
                data.get("reply"),
                data.get("category") or "General",
            )
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, dict):
                return (
                    data.get("priority"),
                    data.get("reply"),
                    data.get("category") or "General",
                )
        except json.JSONDecodeError:
            pass

    for line in raw_text.splitlines():
        lower = line.lower()
        if "priority" in lower and not priority:
            m = re.search(r"(high|medium|low)", line, re.IGNORECASE)
            if m:
                priority = m.group(1).capitalize()
        if not reply:
            m = re.search(r"^\s*(reply|response|answer)\s*:\s*(.+)$", line, re.IGNORECASE)
            if m:
                reply = m.group(2).strip()
        if "category" in lower and category == "General":
            parts = line.split(":", 1)
            if len(parts) == 2 and parts[1].strip():
                category = parts[1].strip()

    return priority, reply, category