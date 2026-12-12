"""
Multi-person profiles — pick/create a name before enrollment or monitor.

Data lives under the persistence store, in profiles/<profile_id>/.
"""

from __future__ import annotations

import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from store import file_lock, profiles_root, read_json, write_json


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_profiles_root() -> Path:
    return profiles_root()


def index_path() -> Path:
    return profiles_root() / "index.json"


def slugify_name(name: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    return base or "profile"


def profile_dir(profile_id: str) -> Path:
    return profiles_root() / profile_id


def list_profiles() -> list[dict[str, Any]]:
    ensure_profiles_root()
    data = read_json(index_path(), {"profiles": []})
    profiles = data.get("profiles") if isinstance(data, dict) else []
    if not isinstance(profiles, list):
        return []
    out = []
    for p in profiles:
        if not isinstance(p, dict) or not p.get("id"):
            continue
        pid = str(p["id"])
        out.append(
            {
                **p,
                "has_baseline": (profile_dir(pid) / "baseline.json").exists(),
                "path": str(profile_dir(pid)),
            }
        )
    out.sort(key=lambda row: str(row.get("name") or "").lower())
    return out


def get_profile(profile_id: str) -> dict[str, Any] | None:
    for p in list_profiles():
        if p.get("id") == profile_id:
            return p
    return None


def create_profile(name: str) -> dict[str, Any]:
    ensure_profiles_root()
    clean = " ".join(name.split()).strip()
    if not clean:
        raise ValueError("Profile name is required.")
    slug = slugify_name(clean)
    profile_id = f"{slug}-{uuid.uuid4().hex[:6]}"
    meta = {
        "id": profile_id,
        "name": clean,
        "created_at": _utc_now(),
        "updated_at": _utc_now(),
    }
    profile_dir(profile_id).mkdir(parents=True, exist_ok=True)
    with file_lock(index_path()):
        data = read_json(index_path(), {"profiles": []})
        profiles = data.get("profiles") if isinstance(data, dict) else []
        if not isinstance(profiles, list):
            profiles = []
        profiles.append(meta)
        write_json(index_path(), {"profiles": profiles, "updated_at": _utc_now()})
    write_json(profile_dir(profile_id) / "profile.json", meta)
    return {**meta, "has_baseline": False, "path": str(profile_dir(profile_id))}


def touch_profile(profile_id: str) -> None:
    with file_lock(index_path()):
        data = read_json(index_path(), {"profiles": []})
        profiles = data.get("profiles") if isinstance(data, dict) else []
        if not isinstance(profiles, list):
            return
        for p in profiles:
            if isinstance(p, dict) and p.get("id") == profile_id:
                p["updated_at"] = _utc_now()
                break
        write_json(index_path(), {"profiles": profiles, "updated_at": _utc_now()})


def profile_has_baseline(profile_id: str) -> bool:
    return (profile_dir(profile_id) / "baseline.json").exists()


def delete_profile(profile_id: str) -> None:
    """Remove one profile, its saved files, and the access records bound to it."""
    from access import drop_profile_invites
    from accounts import drop_profile_access

    clean = str(profile_id or "").strip()
    if not clean or clean != Path(clean).name or clean in {".", ".."}:
        raise ValueError("That profile cannot be deleted.")
    root = profiles_root().resolve()
    target = (root / clean).resolve()
    if target.parent != root:
        raise ValueError("That profile cannot be deleted.")
    if get_profile(clean) is None:
        raise ValueError("That profile was not found.")
    if target.exists():
        if not target.is_dir():
            raise ValueError("That profile cannot be deleted.")
        shutil.rmtree(target)
    with file_lock(index_path()):
        data = read_json(index_path(), {"profiles": []})
        profiles = data.get("profiles") if isinstance(data, dict) else []
        if not isinstance(profiles, list):
            profiles = []
        kept = [
            row
            for row in profiles
            if not (isinstance(row, dict) and row.get("id") == clean)
        ]
        write_json(index_path(), {"profiles": kept, "updated_at": _utc_now()})
    drop_profile_access(clean)
    drop_profile_invites(clean)


def clear_profile_baseline(profile_id: str) -> None:
    path = profile_dir(profile_id) / "baseline.json"
    if path.exists():
        path.unlink()
    th = profile_dir(profile_id) / "thresholds.json"
    if th.exists():
        th.unlink()
