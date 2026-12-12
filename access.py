"""Invite codes that keep each hosted tester on their own profile."""

from __future__ import annotations

import hashlib
import secrets
from datetime import datetime, timezone
from typing import Any

from store import data_dir, file_lock, read_json, write_json


def _invites_path():
    return data_dir() / "access" / "invites.json"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hash_code(code: str) -> str:
    return hashlib.sha256(code.strip().encode("utf-8")).hexdigest()


def _load() -> list[dict[str, Any]]:
    data = read_json(_invites_path(), {"invites": []})
    rows = data.get("invites") if isinstance(data, dict) else []
    return rows if isinstance(rows, list) else []


def _save(rows: list[dict[str, Any]]) -> None:
    write_json(_invites_path(), {"invites": rows, "updated_at": _utc_now()})


def create_invite(label: str = "") -> str:
    """Create an invite and return the code once. Only the hash is stored."""
    code = secrets.token_urlsafe(9)
    path = _invites_path()
    with file_lock(path):
        rows = _load()
        rows.append(
            {
                "id": secrets.token_hex(4),
                "label": " ".join(label.split()).strip(),
                "code_hash": _hash_code(code),
                "profile_id": None,
                "created_at": _utc_now(),
                "used_at": None,
            }
        )
        _save(rows)
    return code


def find_invite(code: str) -> dict[str, Any] | None:
    digest = _hash_code(code)
    if not code.strip():
        return None
    for row in _load():
        if isinstance(row, dict) and row.get("code_hash") == digest:
            return dict(row)
    return None


def bind_invite(code: str, profile_id: str) -> dict[str, Any] | None:
    """Attach the first profile created with this invite. Later uses return that profile."""
    digest = _hash_code(code)
    path = _invites_path()
    with file_lock(path):
        rows = _load()
        for row in rows:
            if not isinstance(row, dict) or row.get("code_hash") != digest:
                continue
            existing = row.get("profile_id")
            if existing:
                return dict(row)
            row["profile_id"] = profile_id
            row["used_at"] = _utc_now()
            _save(rows)
            return dict(row)
    return None


def drop_profile_invites(profile_id: str) -> None:
    """Remove invite rows bound to this profile."""
    path = _invites_path()
    with file_lock(path):
        rows = [
            row
            for row in _load()
            if not (isinstance(row, dict) and row.get("profile_id") == profile_id)
        ]
        _save(rows)


def list_invites() -> list[dict[str, Any]]:
    """Invite status for the admin view. Codes themselves are not stored."""
    out = []
    for row in _load():
        if not isinstance(row, dict):
            continue
        out.append(
            {
                "id": row.get("id"),
                "label": row.get("label") or "",
                "profile_id": row.get("profile_id"),
                "created_at": row.get("created_at"),
                "used_at": row.get("used_at"),
                "status": "in use" if row.get("profile_id") else "unused",
            }
        )
    return out


if __name__ == "__main__":
    import sys

    label = " ".join(sys.argv[1:]).strip()
    print(create_invite(label))
