#!/usr/bin/env python3
"""Create an immutable completed-episode checkpoint for a stopped Step-5 run."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
USAGE_KEYS = ("calls", "prompt_tokens", "completion_tokens", "total_tokens")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_hashes(root: Path) -> dict[str, Any]:
    files: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            files[str(path.relative_to(root))] = sha256(path)
    return {
        "file_count": len(files),
        "total_bytes": sum((root / name).stat().st_size for name in files),
        "files": files,
    }


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def copy_verified(source: Path, destination: Path, expected_hash: str) -> None:
    shutil.copy2(source, destination)
    actual = sha256(destination)
    if actual != expected_hash:
        raise RuntimeError(f"Copy hash mismatch for {source}: {actual} != {expected_hash}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--completed-episodes", type=int, required=True)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--console", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--reason", required=True)
    args = parser.parse_args()

    checkpoint = args.checkpoint_dir.resolve()
    if checkpoint.exists():
        raise SystemExit(f"Refusing to overwrite existing checkpoint: {checkpoint}")
    sources = (args.json, args.console, args.raw, args.config, args.workspace)
    for source in sources:
        if not source.exists():
            raise SystemExit(f"Required source is missing: {source}")

    payload = json.loads(args.json.read_text(encoding="utf-8"))
    episodes = payload.get("episodes", [])
    expected_ids = list(range(args.completed_episodes))
    if [ep.get("episode") for ep in episodes] != expected_ids:
        raise SystemExit(
            f"Expected completed episode indices {expected_ids}, got "
            f"{[ep.get('episode') for ep in episodes]}"
        )
    if payload.get("population_final") is not None:
        raise SystemExit("Run unexpectedly has population_final; refusing checkpoint.")

    source_hashes = {
        str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path): sha256(path)
        for path in sources[:4]
    }
    raw_text = args.raw.read_text(encoding="utf-8", errors="replace")
    console_text = args.console.read_text(encoding="utf-8", errors="replace")
    completed_in_raw = len(re.findall(r"Episode \d+ \[TRAIN\] COMPLETE", raw_text))
    if completed_in_raw != args.completed_episodes:
        raise SystemExit(
            f"Raw log has {completed_in_raw} completed episodes, "
            f"expected {args.completed_episodes}."
        )
    reward_strings = re.findall(r"Total rewards this episode: ([^\n]+)", raw_text)
    if len(reward_strings) != args.completed_episodes:
        raise SystemExit("Raw-log episode reward count mismatch.")
    total_rewards = sum(float(value) for value in reward_strings)

    checkpoint.mkdir(parents=True, exist_ok=False)
    (checkpoint / "logs").mkdir()
    (checkpoint / "configs").mkdir()
    (checkpoint / "workspace_boundary").mkdir()
    copy_verified(
        args.json,
        checkpoint / f"{args.json.stem}_ep0_{args.completed_episodes - 1}.json",
        source_hashes[str(args.json.relative_to(ROOT))],
    )
    copy_verified(
        args.console,
        checkpoint / "logs" / args.console.name,
        source_hashes[str(args.console.relative_to(ROOT))],
    )
    copy_verified(
        args.raw,
        checkpoint / "logs" / args.raw.name,
        source_hashes[str(args.raw.relative_to(ROOT))],
    )
    copy_verified(
        args.config,
        checkpoint / "configs" / args.config.name,
        source_hashes[str(args.config.relative_to(ROOT))],
    )

    last = episodes[-1]
    population = last.get("population_snapshot", [])
    if not population or any("serialize_error" in agent for agent in population):
        raise SystemExit("Boundary population snapshot is incomplete.")
    write_json(checkpoint / f"population_ep{args.completed_episodes}.json", population)

    program_files = last.get("program_files") or {}
    expected_program_names = {
        "initial_program.py",
        ".last_runnable_program.py",
        ".best_program_snapshot.py",
    }
    if set(program_files) != expected_program_names or any(
        not isinstance(value, str) for value in program_files.values()
    ):
        raise SystemExit("Boundary program snapshots are incomplete.")
    for name, text in program_files.items():
        (checkpoint / "workspace_boundary" / name).write_text(text, encoding="utf-8")
    profiles = args.workspace / "profiles"
    if not profiles.is_dir():
        raise SystemExit("Live workspace profiles directory is missing.")
    shutil.copytree(profiles, checkpoint / "workspace_boundary" / "profiles", symlinks=True)
    shutil.copytree(
        args.workspace,
        checkpoint / "workspace_at_stop_partial_next_episode",
        symlinks=True,
    )

    first_population = episodes[0].get("population_snapshot", [])
    initial_templates = [
        agent for agent in first_population if agent.get("id") in set(range(1, 7))
    ]
    if [agent.get("id") for agent in initial_templates] != list(range(1, 7)):
        raise SystemExit("Could not recover the six original agent templates by id.")
    usage = last["llm_usage_cumulative"]
    if set(usage) != set(USAGE_KEYS):
        raise SystemExit(f"Unexpected cumulative usage keys: {sorted(usage)}")

    mas_state = {
        "episode_count": args.completed_episodes,
        "total_rewards": total_rewards,
        "bankruptcy_count": sum(int(ep.get("bankruptcies", 0)) for ep in episodes),
        "stagnation_streak": last["stagnation_streak"],
        "last_episode_cycle_tax_burned": last["cycle_tax_burned"],
        "last_episode_cycle_events": last["cycle_events"],
        "last_effective_rent": last["effective_rent"],
        "max_agent_id": max(agent["id"] for agent in population),
        "population": population,
        "initial_population": initial_templates,
        "evidence": {
            "total_rewards": "Sum of raw-log episode reward totals for completed episodes only.",
            "bankruptcy_count": "Sum of completed-episode bankruptcies in JSON.",
            "initial_population": "Original ids 1-6 recovered from episode-0 snapshots.",
        },
    }
    write_json(checkpoint / f"mas_state_ep{args.completed_episodes}.json", mas_state)
    env_state = {
        "best_score_ever": last["best_score_ever"],
        "last_checkpoint_score": last["last_checkpoint_score"],
        "rollbacks_done": last["rollbacks_done"],
        "workspace": "workspace_boundary",
        "preserve_workspace_across_episodes": True,
        "volatile_code_executor_state": "not persisted by the original runtime; resumed as empty",
    }
    write_json(checkpoint / f"env_state_ep{args.completed_episodes}.json", env_state)
    write_json(checkpoint / f"llm_usage_ep{args.completed_episodes}.json", usage)

    live_program_matches = {
        name: (
            (args.workspace / name).is_file()
            and (args.workspace / name).read_text(encoding="utf-8") == text
        )
        for name, text in program_files.items()
    }
    checkpoint_files = {
        str(path.relative_to(checkpoint)): sha256(path)
        for path in sorted(checkpoint.rglob("*"))
        if path.is_file()
    }
    manifest = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "model": "step-5",
        "api_base": "https://co.air-outer.com/v1",
        "status": args.reason,
        "completed_episodes": args.completed_episodes,
        "completed_episode_indices": expected_ids,
        "resume_from_episode": args.completed_episodes + 1,
        "resume_from_zero_based_index": args.completed_episodes,
        "target_episodes": 20,
        "partial_episode": {
            "episode": args.completed_episodes + 1,
            "completed": False,
            "counted_in_results": False,
            "usage": "Not persisted in JSON; cannot be recovered from logs and is not estimated.",
        },
        "source_sha256": source_hashes,
        "checkpoint_file_sha256": checkpoint_files,
        "workspace_boundary_sha256": tree_hashes(checkpoint / "workspace_boundary"),
        "workspace_at_stop_sha256": tree_hashes(checkpoint / "workspace_at_stop_partial_next_episode"),
        "live_program_matches_boundary_snapshot": live_program_matches,
        "population_agents": len(population),
        "llm_usage_completed_episodes_only": usage,
        "raw_log_evidence": {
            "completed_episodes": completed_in_raw,
            "read_timeout_lines": raw_text.count("Read timed out"),
            "http_429_retry_lines": len(re.findall(r"localhost 429, retry", raw_text)),
            "http_503_retry_lines": len(re.findall(r"localhost 503, retry", raw_text)),
            "all_retry_lines": len(re.findall(r"\[LLM\].*retry in", raw_text)),
            "traceback_lines": raw_text.count("Traceback (most recent call last)"),
            "console_traceback_lines": console_text.count("Traceback (most recent call last)"),
        },
        "limitations": [
            "Python random state was not persisted; resumed stochastic choices cannot be guaranteed identical to an uninterrupted process.",
            "Cloudcast code-executor memory was not persisted; it is resumed empty while filesystem state is restored.",
            "Original agent templates are reconstructed from episode-0 snapshots; live population is restored exactly from the completed boundary.",
            "Partial next-episode API usage was not persisted and is excluded rather than estimated.",
        ],
        "immutability": "This checkpoint directory must not be overwritten; resume writes new output and log files.",
    }
    write_json(checkpoint / "resume_manifest.json", manifest)
    print(json.dumps({
        "checkpoint": str(checkpoint),
        "seed": args.seed,
        "completed_episodes": args.completed_episodes,
        "resume_from_episode": args.completed_episodes + 1,
        "population_agents": len(population),
        "usage": usage,
        "raw_log_evidence": manifest["raw_log_evidence"],
        "live_program_matches_boundary_snapshot": live_program_matches,
    }, indent=2))


if __name__ == "__main__":
    main()
