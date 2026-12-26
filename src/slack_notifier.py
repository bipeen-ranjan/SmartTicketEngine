from typing import Any, Dict, List, Optional, Tuple
import requests

from src.config import ADMIN_APP_URL, APP_NAME, SLACK_WEBHOOK_URL


def post_to_slack(
    text: str, blocks: Optional[List[Dict[str, Any]]] = None
) -> Tuple[bool, str]:
    """
    Send a message to the configured Slack Incoming Webhook.
    Returns (success_bool, message).
    """
    if not SLACK_WEBHOOK_URL:
        return False, "Slack webhook not configured (skipped)."

    payload: Dict[str, Any] = {"text": text}
    if blocks:
        payload["blocks"] = blocks

    try:
        resp = requests.post(SLACK_WEBHOOK_URL, json=payload, timeout=5)
        resp.raise_for_status()
        return True, "Sent to Slack."
    except requests.RequestException as exc:
        return False, f"Slack notification failed: {exc}"


def send_ticket_alert(record: Dict[str, Any]) -> Tuple[bool, str]:
    """Build and send a rich Slack alert with Admin deep-link buttons."""
    ticket_id = record.get("ticket_id", "")
    subject = record.get("subject", "-")
    priority = record.get("parsed_priority") or "Unknown"
    category = record.get("parsed_category") or "General"
    sentiment = record.get("sentiment", "Neutral")
    polarity = float(record.get("polarity", 0.0))
    language = str(record.get("language", "en")).upper()
    topics = record.get("topics", [])
    reply = str(record.get("parsed_reply", "")).strip()
    email = record.get("requester_email", "")
    gap_flagged = bool(record.get("knowledge_gap", {}).get("flagged", False))

    if len(reply) > 180:
        reply = reply[:177] + "..."

    priority_emoji = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}.get(priority, "⚪")
    sentiment_emoji = (
        "😊" if sentiment == "Positive" else "😟" if sentiment == "Negative" else "😐"
    )

    admin_view_url = f"{ADMIN_APP_URL}/?ticket_id={ticket_id}"
    admin_open_url = f"{ADMIN_APP_URL}/?ticket_id={ticket_id}&action=open"
    admin_close_url = f"{ADMIN_APP_URL}/?ticket_id={ticket_id}&action=close"
    admin_fill_url = f"{ADMIN_APP_URL}/?ticket_id={ticket_id}&action=fill_gap"

    header_text = (
        f"🕳️ Knowledge Gap flagged for ticket {ticket_id}"
        if gap_flagged
        else f"{APP_NAME}: {priority_emoji} {priority} | {sentiment_emoji} {sentiment} ({polarity:.2f}) | Category: {category}"
    )

    email_line = f" • *Email:* {email}" if email else ""
    blocks = [
        {"type": "header", "text": {"type": "plain_text", "text": "New Ticket Analysis"}},
        {
            "type": "section",
            "fields": [
                {"type": "mrkdwn", "text": f"*Subject:*\n{subject or '-'}"},
                {"type": "mrkdwn", "text": f"*Priority:*\n{priority}"},
                {"type": "mrkdwn", "text": f"*Category:*\n{category}"},
                {"type": "mrkdwn", "text": f"*Sentiment:*\n{sentiment} ({polarity:.2f})"},
                {"type": "mrkdwn", "text": f"*Language:*\n{language}"},
                {
                    "type": "mrkdwn",
                    "text": f"*Topics:*\n{', '.join(topics) if topics else '-'}",
                },
            ],
        },
        {
            "type": "section",
            "text": {"type": "mrkdwn", "text": f"*Suggested Reply:*\n{reply or '-'}"},
        },
        {
            "type": "context",
            "elements": [
                {
                    "type": "mrkdwn",
                    "text": f"*Ticket ID:* `{ticket_id}` • *Status:* Open{email_line}",
                }
            ],
        },
        {
            "type": "actions",
            "elements": [
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "Open in Admin"},
                    "url": admin_view_url,
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "Mark Open"},
                    "url": admin_open_url,
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "Mark Closed"},
                    "url": admin_close_url,
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "Fill Gap"},
                    "url": admin_fill_url,
                },
            ],
        },
    ]

    return post_to_slack(header_text, blocks)


def send_admin_update(text: str) -> Tuple[bool, str]:
    """Send a short status or gap-fill confirmation message from the Admin Portal."""
    blocks = [{"type": "section", "text": {"type": "mrkdwn", "text": text}}]
    return post_to_slack(text, blocks)