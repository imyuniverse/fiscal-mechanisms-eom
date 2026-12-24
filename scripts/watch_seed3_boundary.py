#!/usr/bin/env python3
"""Signal the main agent when seed 3 reaches episode 18 or the 17:15 deadline."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "outputs" / "step5_replication" / "B3_step5_seed3.json"
SIGNAL_PATH = ROOT / "outputs" / "step5_replication" / "seed3_boundary_signal.json"
DEADLINE = datetime(2026, 12, 22, 17, 15, tzinfo=ZoneInfo("Asia/Shanghai")).timestamp()


def completed_episodes() -> int:
    try:
        payload = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return -1
    return len(payload.get("episodes", []))


def main() -> None:
    if SIGNAL_PATH.exists():
        raise SystemExit(f"Signal already exists: {SIGNAL_PATH}")
    while True:
        count = completed_episodes()
        now = time.time()
        if count >= 18:
            reason = "episode_18_completed"
            break
        if now >= DEADLINE:
            reason = "deadline_1715_reached"
            break
        time.sleep(1)
    signal = {
        "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "reason": reason,
        "completed_episodes": count,
        "resume_from_episode": count + 1,
        "deadline": "2026-12-22T17:15:00+08:00",
    }
    with SIGNAL_PATH.open("x", encoding="utf-8") as handle:
        json.dump(signal, handle, indent=2)
        handle.write("\n")
    print(json.dumps(signal, indent=2))


if __name__ == "__main__":
    main()
