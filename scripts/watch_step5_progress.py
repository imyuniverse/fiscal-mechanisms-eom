#!/usr/bin/env python3
"""Emit one signal when a Step-5 resume progress JSONL gains new rows."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--progress-file", type=Path, required=True)
    parser.add_argument("--signal-file", type=Path, required=True)
    parser.add_argument("--start-line", type=int, default=0)
    parser.add_argument("--metadata-file", type=Path)
    args = parser.parse_args()
    seen = args.start_line
    deadline = time.time() + 48 * 60 * 60
    while time.time() < deadline:
        rows: list[dict] = []
        if args.progress_file.is_file():
            lines = args.progress_file.read_text(encoding="utf-8").splitlines()
            for line in lines[seen:]:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
            if rows:
                seen = len(lines)
        if rows:
            signal = {"reason": "episode_progress", "rows": rows, "observed_lines": seen}
            break
        if args.metadata_file and args.metadata_file.is_file():
            try:
                metadata = json.loads(args.metadata_file.read_text(encoding="utf-8"))
            except ValueError:
                metadata = {}
            if metadata:
                signal = {"reason": "run_finished", "metadata": metadata}
                break
        time.sleep(1)
    else:
        signal = {"reason": "watch_timeout"}
    args.signal_file.parent.mkdir(parents=True, exist_ok=True)
    with args.signal_file.open("x", encoding="utf-8") as handle:
        json.dump({"created_at_utc": datetime.now(timezone.utc).isoformat(), **signal}, handle, indent=2)
        handle.write("\n")
    print(json.dumps(signal, indent=2))


if __name__ == "__main__":
    main()
