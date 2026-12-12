"""Send a personal sign-in link by email."""

from __future__ import annotations

import html
import json
import os
import urllib.error
import urllib.request
from typing import Any


def mail_configured() -> bool:
    return bool(os.environ.get("RESEND_API_KEY", "").strip())


def mail_from() -> str:
    return os.environ.get("WINGMAN_MAIL_FROM", "").strip() or "Wingman <hello@bigboy.build>"


def send_magic_link(email: str, link: str) -> dict[str, Any]:
    """Send one sign-in link. Raises RuntimeError when sending is unavailable or fails."""
    api_key = os.environ.get("RESEND_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Email sending is not configured.")
    if not link.startswith("https://") and not link.startswith("http://"):
        raise RuntimeError("The sign-in link needs a full web address before it can be emailed.")
    safe_link = html.escape(link, quote=True)
    payload = {
        "from": mail_from(),
        "to": [email.strip()],
        "subject": "Your sign-in link for Wingman",
        "text": (
            "Open this link to sign in to Wingman Voice Pilot.\n\n"
            f"{link}\n\n"
            "The same link opens your profile again later. "
            "If you were not expecting this, you can ignore this email."
        ),
        "html": (
            "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<title>Your sign-in link for Wingman</title></head><body>"
            "<h1>Your sign-in link for Wingman</h1>"
            "<p>Open this link to sign in to Wingman Voice Pilot. "
            "The same link opens your profile again later.</p>"
            f"<p><a href=\"{safe_link}\">Open Wingman</a></p>"
            f"<p>{safe_link}</p>"
            "<p>If you were not expecting this, you can ignore this email.</p>"
            "</body></html>"
        ),
    }
    request = urllib.request.Request(
        "https://api.resend.com/emails",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "wingman-voice-pilot",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:200]
        raise RuntimeError(f"The sign-in email could not be sent ({exc.code}). {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError("The sign-in email could not be sent.") from exc
    try:
        parsed = json.loads(body) if body else {}
    except json.JSONDecodeError:
        parsed = {}
    return {"id": parsed.get("id") if isinstance(parsed, dict) else None}
