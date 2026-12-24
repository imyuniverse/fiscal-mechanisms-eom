#!/usr/bin/env python3
"""Run the B3 Step-5 replication without changing experimental parameters.

Credentials are read only from STEP_API_KEY/LOCALHOST_API_KEY. Secrets are
never read from or written to files, configs, or logs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = ROOT / "global_configs" / "dirB_B3_tax_adaptive_rent.json"
OUT_DIR = ROOT / "outputs" / "step5_replication"
MODEL = "step-5"
API_BASE = "https://co.air-outer.com/v1"
INPUT_CNY_PER_MTOK = 7.0
OUTPUT_CNY_PER_MTOK = 20.0
ALLOWED_DIFF_KEYS = {"profile", "run.output", "run.num_episodes", "model.name", "model.api_base"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_key() -> str:
    key = os.environ.get("STEP_API_KEY") or os.environ.get("LOCALHOST_API_KEY")
    if not key:
        raise SystemExit("No Step-5 credential found; use STEP_API_KEY or LOCALHOST_API_KEY.")
    if not re.fullmatch(r"[A-Za-z0-9._-]{8,512}", key):
        raise SystemExit("Credential has unexpected format; refusing to use it.")
    return key


def prepare_config(seed: int, episodes: int, smoke: bool) -> tuple[Path, Path]:
    cfg = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    label = f"B3_step5_seed{seed}" + ("_smoke" if smoke else "")
    out_json = OUT_DIR / f"{label}.json"
    config_path = OUT_DIR / "configs" / f"{label}.json"
    cfg["profile"] = label
    cfg["run"]["num_episodes"] = episodes
    cfg["run"]["output"] = str(out_json.relative_to(ROOT))
    cfg["model"]["name"] = MODEL
    cfg["model"]["api_base"] = API_BASE
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    validate_config_delta(cfg)
    return config_path, out_json


def validate_config_delta(cfg: dict) -> None:
    base = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    diffs: set[str] = set()

    def walk(a, b, prefix=""):
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(set(a) | set(b)):
                walk(a.get(key), b.get(key), f"{prefix}.{key}" if prefix else key)
        elif a != b:
            diffs.add(prefix)

    walk(base, cfg)
    unexpected = diffs - ALLOWED_DIFF_KEYS
    if unexpected:
        raise SystemExit(f"Unexpected config changes: {sorted(unexpected)}")


def estimate_cost_cny(usage: dict) -> float:
    return (
        int(usage.get("prompt_tokens", 0)) * INPUT_CNY_PER_MTOK
        + int(usage.get("completion_tokens", 0)) * OUTPUT_CNY_PER_MTOK
    ) / 1_000_000


def run_one(seed: int, episodes: int, smoke: bool, key: str) -> dict:
    config_path, out_json = prepare_config(seed, episodes, smoke)
    label = config_path.stem
    console_log = OUT_DIR / "logs" / f"{label}_console.log"
    metadata_path = OUT_DIR / "metadata" / f"{label}.json"
    console_log.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    before = sorted((ROOT / "logs").glob(f"{label}_*.log"))
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = str(seed)
    env["LOCALHOST_API_KEY"] = key
    started = time.monotonic()
    started_at = datetime.now(timezone.utc).isoformat()
    returncode = 1
    with console_log.open("w", encoding="utf-8") as handle:
        proc = subprocess.Popen(
            [sys.executable, "main.py", str(config_path)],
            cwd=ROOT,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        try:
            returncode = proc.wait(timeout=48 * 60 * 60)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    elapsed = time.monotonic() - started
    after = sorted((ROOT / "logs").glob(f"{label}_*.log"))
    raw_logs = [p for p in after if p not in before]
    usage = None
    if out_json.is_file():
        try:
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            if payload.get("episodes"):
                usage = payload["episodes"][-1].get("llm_usage_cumulative")
        except (ValueError, KeyError):
            pass
    metadata = {
        "label": label,
        "model": MODEL,
        "api_base": API_BASE,
        "seed": seed,
        "requested_episodes": episodes,
        "smoke": smoke,
        "started_at_utc": started_at,
        "wall_seconds": elapsed,
        "returncode": returncode,
        "config": str(config_path.relative_to(ROOT)),
        "config_sha256": sha256(config_path),
        "output": str(out_json.relative_to(ROOT)),
        "output_sha256": sha256(out_json) if out_json.is_file() else None,
        "console_log": str(console_log.relative_to(ROOT)),
        "console_log_sha256": sha256(console_log),
        "raw_logs": [str(p.relative_to(ROOT)) for p in raw_logs],
        "raw_log_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in raw_logs},
        "finalized": bool(out_json.is_file() and json.loads(out_json.read_text()).get("population_final")),
        "usage": usage,
        "list_price_cost_cny_estimate": estimate_cost_cny(usage) if usage else None,
        "pricing": {
            "currency": "CNY",
            "input_per_mtok_cny": INPUT_CNY_PER_MTOK,
            "output_per_mtok_cny": OUTPUT_CNY_PER_MTOK,
            "source": "https://platform.stepfun.com/docs/zh/pricing/details",
            "accessed_date": "2026-12-21",
            "note": "Upper-bound list-price estimate; cached-input discounts are not applied. Not a billing statement.",
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke", "full"])
    parser.add_argument("--seed", type=int, choices=(1, 2, 3))
    args = parser.parse_args()
    key = load_key()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.mode == "smoke":
        result = run_one(seed=1, episodes=1, smoke=True, key=key)
        raise SystemExit(0 if result["returncode"] == 0 and result["finalized"] else 1)
    seeds = (args.seed,) if args.seed else (1, 2, 3)
    for seed in seeds:
        result = run_one(seed=seed, episodes=20, smoke=False, key=key)
        if result["returncode"] != 0 or not result["finalized"]:
            print(f"Stopping after seed {seed}; incomplete/failed runs are not retried or replaced.", file=sys.stderr)
            raise SystemExit(1)


if __name__ == "__main__":
    main()
