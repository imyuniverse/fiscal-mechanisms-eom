#!/usr/bin/env python3
"""Signal explicit quota, balance, authentication, or run-failure errors."""

from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

PATTERNS = [
    r"402 Client Error",
    r"(?i)insufficient[_ ]quota",
    r"(?i)insufficient[ _-]+balance",
    r"(?i)quota exhausted",
    r"(?i)payment required",
    r"401 Client Error",
    r"403 Client Error",
    r"(?i)invalid api key",
    r"(?i)api key expired",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--signal-file", type=Path, required=True)
    parser.add_argument("--metadata-file", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "logs"
    console = root / "outputs" / "step5_replication" / "logs" / f"{args.label}_console.log"
    offsets: dict[Path, int] = {}
    deadline = time.time() + 48 * 60 * 60
    while time.time() < deadline:
        candidates = sorted(raw_dir.glob(f"{args.label}_*.log"))
        if console.is_file():
            candidates.append(console)
        match = None
        for path in candidates:
            if not path.is_file():
                continue
            offset = offsets.get(path, 0)
            text = path.read_text(encoding="utf-8", errors="replace")
            fresh = text[offset:]
            offsets[path] = len(text)
            for pattern in PATTERNS:
                match = re.search(pattern, fresh)
                if match:
                    signal = {
                        "reason": "explicit_api_error",
                        "file": str(path),
                        "pattern": pattern,
                        "matched_text": match.group(0),
                    }
                    break
            else:
                match = None
            if match:
                break
        else:
            match = None
        if match:
            break
        if args.metadata_file.is_file():
            try:
                metadata = json.loads(args.metadata_file.read_text(encoding="utf-8"))
            except ValueError:
                metadata = {}
            if metadata and (metadata.get("returncode") != 0 or metadata.get("error_type")):
                signal = {"reason": "run_failed", "metadata": metadata}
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
