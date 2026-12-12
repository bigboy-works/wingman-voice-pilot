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


def _links_path():
    return data_dir() / "access" / "login_links.json"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _name_key(name: str) -> str:
    return " ".join(name.split()).strip().lower()


def _clean_part(value: str) -> str:
    return " ".join((value or "").split()).strip()


def _email_key(email: str) -> str:
    return (email or "").strip().lower()


def valid_email(email: str) -> bool:
    key = _email_key(email)
    if not key or " " in key or key.count("@") != 1:
        return False
    local, domain = key.split("@")
    return bool(local) and "." in domain and not domain.startswith(".") and not domain.endswith(".")


def display_name(first_name: str, last_name: str) -> str:
    return f"{_clean_part(first_name)} {_clean_part(last_name)}".strip()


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


def validate_new_account(first_name: str, last_name: str, email: str, password: str) -> None:
    if not _clean_part(first_name):
        raise ValueError("First name is required.")
    if not _clean_part(last_name):
        raise ValueError("Last name is required.")
    if not valid_email(email):
        raise ValueError("Enter an email address.")
    if len(password) < 4:
        raise ValueError("Use a password of at least 4 characters.")
    key = _email_key(email)
    for row in _load():
        if isinstance(row, dict) and row.get("email_key") == key:
            raise ValueError("That email already has an account. Sign in instead.")


def create_account(
    first_name: str,
    last_name: str,
    email: str,
    password: str,
    profile_id: str,
) -> dict[str, Any]:
    validate_new_account(first_name, last_name, email, password)
    first = _clean_part(first_name)
    last = _clean_part(last_name)
    name = display_name(first, last)
    key = _email_key(email)
    path = _accounts_path()
    with file_lock(path):
        rows = _load()
        for row in rows:
            if isinstance(row, dict) and row.get("email_key") == key:
                raise ValueError("That email already has an account. Sign in instead.")
        salt = secrets.token_hex(16)
        account = {
            "first_name": first,
            "last_name": last,
            "name": name,
            "name_key": _name_key(name),
            "email": key,
            "email_key": key,
            "salt": salt,
            "password_hash": _hash_password(password, salt),
            "profile_id": profile_id,
            "created_at": _utc_now(),
        }
        rows.append(account)
        _save(rows)
    return {"name": name, "email": key, "profile_id": profile_id}


def drop_profile_access(profile_id: str) -> None:
    """Remove the account and sign-in links bound to this profile."""
    accounts_path = _accounts_path()
    with file_lock(accounts_path):
        rows = [
            row
            for row in _load()
            if not (isinstance(row, dict) and row.get("profile_id") == profile_id)
        ]
        _save(rows)
    links_path = _links_path()
    with file_lock(links_path):
        rows = [
            row
            for row in _load_links()
            if not (isinstance(row, dict) and row.get("profile_id") == profile_id)
        ]
        _save_links(rows)


def list_accounts() -> list[dict[str, Any]]:
    rows = []
    for row in _load():
        if not isinstance(row, dict):
            continue
        rows.append(
            {
                "first_name": row.get("first_name") or "",
                "last_name": row.get("last_name") or "",
                "name": row.get("name") or "",
                "email": row.get("email") or "",
                "created_at": row.get("created_at") or "",
                "profile_id": row.get("profile_id") or "",
            }
        )
    return rows


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.strip().encode("utf-8")).hexdigest()


def _load_links() -> list[dict[str, Any]]:
    data = read_json(_links_path(), {"links": []})
    rows = data.get("links") if isinstance(data, dict) else []
    return rows if isinstance(rows, list) else []


def _save_links(rows: list[dict[str, Any]]) -> None:
    write_json(_links_path(), {"links": rows, "updated_at": _utc_now()})


def profile_id_for_name(name: str) -> str | None:
    """Return the profile already tied to this name, if one exists."""
    key = _name_key(name)
    if not key:
        return None
    for row in _load():
        if isinstance(row, dict) and row.get("name_key") == key and row.get("profile_id"):
            return str(row["profile_id"])
    for row in _load_links():
        if isinstance(row, dict) and row.get("name_key") == key and row.get("profile_id"):
            return str(row["profile_id"])
    return None


def profile_id_for_email(email: str) -> str | None:
    """Return the profile already tied to this email address, if one exists."""
    key = _email_key(email)
    if not key:
        return None
    for row in _load():
        if isinstance(row, dict) and row.get("email_key") == key and row.get("profile_id"):
            return str(row["profile_id"])
    for row in _load_links():
        if isinstance(row, dict) and row.get("email_key") == key and row.get("profile_id"):
            return str(row["profile_id"])
    return None


def link_created_recently(email: str, within_seconds: int = 60) -> bool:
    """Return True when a sign-in link for this email was created in the cooldown window."""
    key = _email_key(email)
    if not key:
        return False
    newest = None
    for row in _load_links():
        if not isinstance(row, dict) or row.get("email_key") != key:
            continue
        created = str(row.get("created_at") or "")
        if newest is None or created > newest:
            newest = created
    if not newest:
        return False
    try:
        created_at = datetime.fromisoformat(newest)
    except ValueError:
        return False
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    age = (datetime.now(timezone.utc) - created_at).total_seconds()
    return age < within_seconds


def create_login_link(name: str, profile_id: str, email: str = "") -> str:
    """Create a personal login link and return the token once. Only the hash is stored."""
    clean = " ".join(name.split()).strip()
    if not clean:
        raise ValueError("A name is required for a login link.")
    email_key = _email_key(email)
    token = secrets.token_urlsafe(24)
    path = _links_path()
    with file_lock(path):
        rows = _load_links()
        rows.append(
            {
                "name": clean,
                "name_key": _name_key(clean),
                "email": email_key,
                "email_key": email_key,
                "token_hash": _hash_token(token),
                "profile_id": profile_id,
                "created_at": _utc_now(),
                "used_at": None,
            }
        )
        _save_links(rows)
    return token


def redeem_login_link(token: str) -> dict[str, Any] | None:
    """Open the profile bound to this personal link. Later uses return the same profile."""
    clean = (token or "").strip()
    if not clean:
        return None
    digest = _hash_token(clean)
    path = _links_path()
    with file_lock(path):
        rows = _load_links()
        for row in rows:
            if not isinstance(row, dict) or row.get("token_hash") != digest:
                continue
            if not row.get("profile_id"):
                return None
            if not row.get("used_at"):
                row["used_at"] = _utc_now()
                _save_links(rows)
            return {
                "name": row.get("name") or "",
                "email": row.get("email") or "",
                "profile_id": row.get("profile_id"),
            }
    return None


def list_login_links() -> list[dict[str, Any]]:
    rows = []
    for row in _load_links():
        if not isinstance(row, dict):
            continue
        rows.append(
            {
                "name": row.get("name") or "",
                "email": row.get("email") or "",
                "profile_id": row.get("profile_id") or "",
                "created_at": row.get("created_at") or "",
                "status": "opened" if row.get("used_at") else "not opened yet",
            }
        )
    return rows


def authenticate(email: str, password: str) -> dict[str, Any] | None:
    key = _email_key(email)
    if not key or not password:
        return None
    for row in _load():
        if not isinstance(row, dict):
            continue
        stored_email = row.get("email_key")
        if stored_email:
            if stored_email != key:
                continue
        elif row.get("name_key") != _name_key(email):
            continue
        salt = str(row.get("salt") or "")
        expected = str(row.get("password_hash") or "")
        if salt and hmac.compare_digest(_hash_password(password, salt), expected):
            return {
                "name": row.get("name") or email,
                "email": row.get("email") or "",
                "profile_id": row.get("profile_id"),
            }
        return None
    return None
