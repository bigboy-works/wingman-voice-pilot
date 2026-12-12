"""Friend login accounts. Each account opens only its own profile."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import datetime, timezone
from typing import Any

from store import data_dir, file_lock, read_json, write_json


def _accounts_path():
    return data_dir() / "access" / "accounts.json"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _name_key(name: str) -> str:
    return " ".join(name.split()).strip().lower()


def _hash_password(password: str, salt: str) -> str:
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        120_000,
    )
    return digest.hex()


def _load() -> list[dict[str, Any]]:
    data = read_json(_accounts_path(), {"accounts": []})
    rows = data.get("accounts") if isinstance(data, dict) else []
    return rows if isinstance(rows, list) else []


def _save(rows: list[dict[str, Any]]) -> None:
    write_json(_accounts_path(), {"accounts": rows, "updated_at": _utc_now()})


def validate_new_account(name: str, password: str) -> None:
    clean = " ".join(name.split()).strip()
    if not clean:
        raise ValueError("Your name is required.")
    if len(password) < 4:
        raise ValueError("Use a password of at least 4 characters.")
    key = _name_key(clean)
    for row in _load():
        if isinstance(row, dict) and row.get("name_key") == key:
            raise ValueError("That name already has an account. Sign in instead.")


def create_account(name: str, password: str, profile_id: str) -> dict[str, Any]:
    clean = " ".join(name.split()).strip()
    if not clean:
        raise ValueError("Your name is required.")
    if len(password) < 4:
        raise ValueError("Use a password of at least 4 characters.")
    key = _name_key(clean)
    path = _accounts_path()
    with file_lock(path):
        rows = _load()
        for row in rows:
            if isinstance(row, dict) and row.get("name_key") == key:
                raise ValueError("That name already has an account. Sign in instead.")
        salt = secrets.token_hex(16)
        account = {
            "name": clean,
            "name_key": key,
            "salt": salt,
            "password_hash": _hash_password(password, salt),
            "profile_id": profile_id,
            "created_at": _utc_now(),
        }
        rows.append(account)
        _save(rows)
    return {"name": clean, "profile_id": profile_id}


def list_accounts() -> list[dict[str, Any]]:
    rows = []
    for row in _load():
        if not isinstance(row, dict):
            continue
        rows.append(
            {
                "name": row.get("name") or "",
                "created_at": row.get("created_at") or "",
                "profile_id": row.get("profile_id") or "",
            }
        )
    return rows


def authenticate(name: str, password: str) -> dict[str, Any] | None:
    key = _name_key(name)
    if not key or not password:
        return None
    for row in _load():
        if not isinstance(row, dict) or row.get("name_key") != key:
            continue
        salt = str(row.get("salt") or "")
        expected = str(row.get("password_hash") or "")
        if salt and hmac.compare_digest(_hash_password(password, salt), expected):
            return {
                "name": row.get("name") or name,
                "profile_id": row.get("profile_id"),
            }
        return None
    return None
