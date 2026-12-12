"""
Multi-person local profiles — pick/create a name before enrollment or monitor.

Data lives under logs/profiles/<profile_id>/.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
PROFILES_ROOT = LOGS_DIR / "profiles"
INDEX_PATH = PROFILES_ROOT / "index.json"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_profiles_root() -> Path:
    PROFILES_ROOT.mkdir(parents=True, exist_ok=True)
    return PROFILES_ROOT


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return default


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def slugify_name(name: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    return base or "profile"


def profile_dir(profile_id: str) -> Path:
    return PROFILES_ROOT / profile_id


def list_profiles() -> list[dict[str, Any]]:
    ensure_profiles_root()
    data = _read_json(INDEX_PATH, {"profiles": []})
    profiles = data.get("profiles") if isinstance(data, dict) else []
    if not isinstance(profiles, list):
        return []
    # Enrich with baseline presence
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
    data = _read_json(INDEX_PATH, {"profiles": []})
    profiles = data.get("profiles") if isinstance(data, dict) else []
    if not isinstance(profiles, list):
        profiles = []
    profiles.append(meta)
    _write_json(INDEX_PATH, {"profiles": profiles, "updated_at": _utc_now()})
    _write_json(profile_dir(profile_id) / "profile.json", meta)
    return {**meta, "has_baseline": False, "path": str(profile_dir(profile_id))}


def touch_profile(profile_id: str) -> None:
    data = _read_json(INDEX_PATH, {"profiles": []})
    profiles = data.get("profiles") if isinstance(data, dict) else []
    if not isinstance(profiles, list):
        return
    for p in profiles:
        if isinstance(p, dict) and p.get("id") == profile_id:
            p["updated_at"] = _utc_now()
            break
    _write_json(INDEX_PATH, {"profiles": profiles, "updated_at": _utc_now()})


def profile_has_baseline(profile_id: str) -> bool:
    return (profile_dir(profile_id) / "baseline.json").exists()


def clear_profile_baseline(profile_id: str) -> None:
    path = profile_dir(profile_id) / "baseline.json"
    if path.exists():
        path.unlink()
    th = profile_dir(profile_id) / "thresholds.json"
    if th.exists():
        th.unlink()
