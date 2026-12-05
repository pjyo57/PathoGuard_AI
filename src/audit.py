import json
from pathlib import Path
from datetime import datetime, timezone
from threading import Lock
from typing import Any
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]

AUDIT_PATH = ROOT / "artifacts" / "audit" / "events.jsonl"
_AUDIT_LOCK = Lock()


def log_event(
    event_type: str,
    data: dict[str, Any],
    path: str | Path | None = None,
) -> dict[str, Any]:
    path = AUDIT_PATH if path is None else Path(path)
    event = {
        "event_id": str(uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_type": event_type,
        "data": data,
    }

    line = json.dumps(event, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with _AUDIT_LOCK, path.open("a", encoding="utf-8") as file:
        file.write(line)

    return event


def read_events(path: str | Path | None = None) -> list[dict[str, Any]]:
    path = AUDIT_PATH if path is None else Path(path)
    with _AUDIT_LOCK:
        try:
            with path.open(encoding="utf-8") as file:
                return [json.loads(line) for line in file if line.strip()]
        except FileNotFoundError:
            return []
