"""
Durable JSON store for profile calibration.

The Streamlit app is the server. This module is the persistence backend:
files live under WINGMAN_DATA_DIR when set, otherwise under logs/.
Writes are atomic, and profile-index updates take a file lock so two
testers saving at once do not overwrite each other.
"""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parent


def data_dir() -> Path:
    raw = os.environ.get("WINGMAN_DATA_DIR", "").strip()
    path = Path(raw).expanduser() if raw else ROOT / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def profiles_root() -> Path:
    path = data_dir() / "profiles"
    path.mkdir(parents=True, exist_ok=True)
    return path


def hosted_mode() -> bool:
    return os.environ.get("WINGMAN_HOSTED", "").strip().lower() in {"1", "true", "yes"}


def read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (json.JSONDecodeError, OSError):
        return default


def write_json(path: Path, payload: Any) -> None:
    """Write JSON by replacing the file, so a crash leaves the previous copy."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


@contextmanager
def file_lock(path: Path) -> Iterator[None]:
    """Exclusive lock beside a shared file, used for the profile index and invites."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    with lock_path.open("a+", encoding="utf-8") as handle:
        try:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        except ImportError:
            pass
        try:
            yield
        finally:
            try:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except ImportError:
                pass
