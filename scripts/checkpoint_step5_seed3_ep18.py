#!/usr/bin/env python3
"""Create the immutable seed-3 episode-18 checkpoint after a failed episode 19.

The first 17 episodes come from the original run; episode 18 comes from the
first resume. Partial episode 19 is preserved as failure evidence but excluded
from completed-episode state, usage, and cost estimates.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "step5_replication"
PREV_CHECKPOINT = OUT_DIR / "checkpoints" / "seed3_ep17"
CHECKPOINT = OUT_DIR / "checkpoints" / "seed3_ep18"
FAILED_LABEL = "B3_step5_seed3_resume_ep18_20"
FAILED_OUTPUT = OUT_DIR / f"{FAILED_LABEL}.json"
FAILED_CONSOLE = OUT_DIR / "logs" / f"{FAILED_LABEL}_console.log"
FAILED_CONFIG = OUT_DIR / "configs" / f"{FAILED_LABEL}.json"
FAILED_METADATA = OUT_DIR / "metadata" / f"{FAILED_LABEL}.json"
FAILED_PROGRESS = OUT_DIR / "progress" / f"{FAILED_LABEL}.jsonl"
USAGE_KEYS = ("calls", "prompt_tokens", "completion_tokens", "total_tokens")
EPISODE_COMPLETE = re.compile(r"📊 Episode (\d+) \[TRAIN\] COMPLETE")
EPISODE_SUMMARY = re.compile(
    r"→ terminal_score=(\S+)  checkpoint_score=(\S+)  success=\S+"
    r"  pop=(\d+)  calls=(\d+)  cycle_tax=(\S+)"
)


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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def copy_verified(source: Path, destination: Path, expected_hash: str) -> None:
    shutil.copy2(source, destination)
    actual = sha256(destination)
    if actual != expected_hash:
        raise RuntimeError(f"Copy hash mismatch for {source}: {actual} != {expected_hash}")


def verify_hash(path: Path, expected: str, label: str) -> None:
    if sha256(path) != expected:
        raise RuntimeError(f"{label} hash mismatch: {path}")


def verify_previous_checkpoint(manifest: dict) -> None:
    for rel, expected in manifest["checkpoint_file_sha256"].items():
        verify_hash(PREV_CHECKPOINT / rel, expected, "Previous checkpoint file")
    for key, directory in (
        ("workspace_boundary_sha256", "workspace_boundary"),
        ("workspace_at_stop_sha256", "workspace_at_stop_partial_next_episode"),
    ):
        for rel, expected in manifest[key]["files"].items():
            verify_hash(PREV_CHECKPOINT / directory / rel, expected, "Previous checkpoint workspace")


def align_row(episode: dict, row: tuple[str, ...], label: str) -> None:
    terminal, checkpoint, population, calls, tax = row
    observed = (terminal, checkpoint, int(population), int(calls))
    expected = (
        str(episode["terminal_score"]),
        str(episode["last_checkpoint_score"]),
        len(episode["population_snapshot"]),
        episode["llm_usage_episode"]["calls"],
    )
    if observed != expected or abs(float(tax) - episode["cycle_tax_burned"]) > 0.00005001:
        raise RuntimeError(f"JSON/log mismatch: {label}, episode {episode['episode'] + 1}")


def main() -> None:
    if CHECKPOINT.exists():
        raise SystemExit(f"Refusing to overwrite existing checkpoint: {CHECKPOINT}")
    required = (
        FAILED_OUTPUT,
        FAILED_CONSOLE,
        FAILED_CONFIG,
        FAILED_METADATA,
        FAILED_PROGRESS,
    )
    for path in required:
        if not path.is_file():
            raise SystemExit(f"Required source is missing: {path}")

    prev_manifest_path = PREV_CHECKPOINT / "resume_manifest.json"
    prev_manifest = json.loads(prev_manifest_path.read_text(encoding="utf-8"))
    if prev_manifest.get("completed_episodes") != 17 or prev_manifest.get("resume_from_episode") != 18:
        raise SystemExit("Previous checkpoint is not the expected episode-17 boundary.")
    verify_previous_checkpoint(prev_manifest)

    metadata = json.loads(FAILED_METADATA.read_text(encoding="utf-8"))
    if metadata.get("returncode") == 0 or metadata.get("finalized"):
        raise SystemExit("Failed-run metadata is not in the expected failed state.")
    if metadata.get("error_type") != "ConnectionError":
        raise SystemExit(f"Unexpected failure type: {metadata.get('error_type')}")
    if len(metadata.get("raw_logs", [])) != 1:
        raise SystemExit("Expected exactly one failed-resume raw log.")
    failed_raw = ROOT / metadata["raw_logs"][0]
    verify_hash(FAILED_OUTPUT, metadata["output_sha256"], "Failed output")
    failed_console_text = FAILED_CONSOLE.read_text(encoding="utf-8")
    failed_console_current_hash = sha256(FAILED_CONSOLE)
    failed_console_recorded_hash = metadata["console_log_sha256"]
    if failed_console_current_hash == failed_console_recorded_hash:
        console_hash_note = "Metadata console hash matches the final console file."
    else:
        marker = '\n{\n  "label": "B3_step5_seed3_resume_ep18_20",'
        if marker not in failed_console_text or '"error_type": "ConnectionError"' not in failed_console_text:
            raise SystemExit("Console hash mismatch is not explained by the known metadata echo/buffering artifact.")
        console_hash_note = (
            "Metadata recorded a pre-flush console hash; the final console contains the flushed failure output "
            "and an echoed metadata JSON. Both hashes are preserved; the current final-file hash is used for the checkpoint copy."
        )
    verify_hash(FAILED_CONFIG, metadata["config_sha256"], "Failed config")
    verify_hash(failed_raw, metadata["raw_log_sha256"][metadata["raw_logs"][0]], "Failed raw log")

    payload = json.loads(FAILED_OUTPUT.read_text(encoding="utf-8"))
    episodes = payload.get("episodes", [])
    if [ep.get("episode") for ep in episodes] != list(range(18)):
        raise SystemExit("Failed output does not contain exactly completed episodes 1-18.")
    if payload.get("population_final") is not None:
        raise SystemExit("Failed output unexpectedly has population_final.")

    prev_source_rel = next(
        key for key in prev_manifest["source_sha256"]
        if key.startswith("outputs/step5_replication/B3") and key.endswith(".json")
    )
    prev_source = ROOT / prev_source_rel
    verify_hash(prev_source, prev_manifest["source_sha256"][prev_source_rel], "Previous source output")
    prev_payload = json.loads(prev_source.read_text(encoding="utf-8"))
    if prev_payload["episodes"] != episodes[:17]:
        raise SystemExit("Episodes 1-17 changed between checkpoints.")

    prev_raw_rel = next(key for key in prev_manifest["source_sha256"] if key.startswith("logs/"))
    prev_raw = ROOT / prev_raw_rel
    verify_hash(prev_raw, prev_manifest["source_sha256"][prev_raw_rel], "Previous raw log")
    prev_text = prev_raw.read_text(encoding="utf-8")
    failed_text = failed_raw.read_text(encoding="utf-8")
    prev_completions = [int(n) for n in EPISODE_COMPLETE.findall(prev_text)]
    failed_completions = [int(n) for n in EPISODE_COMPLETE.findall(failed_text)]
    if prev_completions != list(range(1, 18)):
        raise SystemExit("Previous raw log does not contain exactly episodes 1-17.")
    if failed_completions != [18]:
        raise SystemExit("Failed resume raw log must contain only completed episode 18.")
    prev_rows = EPISODE_SUMMARY.findall(prev_text)
    failed_rows = EPISODE_SUMMARY.findall(failed_text)
    if len(prev_rows) != 17 or len(failed_rows) != 1:
        raise SystemExit("Raw-log summary count mismatch.")
    for episode, row in zip(episodes[:17], prev_rows, strict=True):
        align_row(episode, row, str(prev_raw))
    align_row(episodes[17], failed_rows[0], str(failed_raw))

    progress_rows = [
        json.loads(line) for line in FAILED_PROGRESS.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if len(progress_rows) != 1 or progress_rows[0].get("episode") != 18:
        raise SystemExit("Failed resume progress must contain only episode 18.")
    last = episodes[-1]
    progress = progress_rows[0]
    if progress.get("terminal_score") != last["terminal_score"]:
        raise SystemExit("Progress score mismatch for episode 18.")
    if progress.get("episode_calls") != last["llm_usage_episode"]["calls"]:
        raise SystemExit("Progress calls mismatch for episode 18.")
    if progress.get("cumulative_usage") != last["llm_usage_cumulative"]:
        raise SystemExit("Progress cumulative usage mismatch for episode 18.")
    if progress.get("partial_episode_usage_estimated") is not False:
        raise SystemExit("Progress partial-usage disclosure mismatch.")

    usage = last["llm_usage_cumulative"]
    if set(usage) != set(USAGE_KEYS):
        raise SystemExit("Unexpected cumulative usage schema.")
    for key in USAGE_KEYS:
        if sum(ep["llm_usage_episode"][key] for ep in episodes) != usage[key]:
            raise SystemExit(f"Cumulative usage mismatch: {key}")
    if usage["prompt_tokens"] + usage["completion_tokens"] != usage["total_tokens"]:
        raise SystemExit("Token components mismatch.")
    if metadata.get("usage_before_resume") != episodes[16]["llm_usage_cumulative"]:
        raise SystemExit("Failed-resume usage baseline mismatch.")

    population = last.get("population_snapshot", [])
    if not population or any("serialize_error" in agent for agent in population):
        raise SystemExit("Episode-18 population snapshot is incomplete.")
    program_files = last.get("program_files") or {}
    expected_program_names = {
        "initial_program.py",
        ".last_runnable_program.py",
        ".best_program_snapshot.py",
    }
    if set(program_files) != expected_program_names or any(not isinstance(v, str) for v in program_files.values()):
        raise SystemExit("Episode-18 program snapshots are incomplete.")

    live_workspace = ROOT / metadata["workspace"]
    prev_boundary = PREV_CHECKPOINT / "workspace_boundary"
    if tree_hashes(live_workspace / "profiles") != tree_hashes(prev_boundary / "profiles"):
        raise SystemExit("Live profiles differ from the previous boundary; cannot reconstruct ep18 boundary safely.")
    for name, text in program_files.items():
        live = live_workspace / name
        if not live.is_file() or live.read_text(encoding="utf-8") != text:
            raise SystemExit(f"Live program differs from episode-18 boundary snapshot: {name}")

    reward_strings = re.findall(r"Total rewards this episode: ([^\n]+)", prev_text + "\n" + failed_text)
    if len(reward_strings) != 18:
        raise SystemExit("Combined raw-log reward count mismatch.")
    total_rewards = sum(float(value) for value in reward_strings)

    CHECKPOINT.mkdir(parents=True, exist_ok=False)
    (CHECKPOINT / "logs").mkdir()
    (CHECKPOINT / "configs").mkdir()
    (CHECKPOINT / "workspace_boundary").mkdir()
    source_hashes = {
        str(path.relative_to(ROOT)): sha256(path)
        for path in (FAILED_OUTPUT, FAILED_CONSOLE, failed_raw, FAILED_CONFIG)
    }
    copy_verified(
        FAILED_OUTPUT,
        CHECKPOINT / f"{FAILED_LABEL}_ep0_17.json",
        source_hashes[str(FAILED_OUTPUT.relative_to(ROOT))],
    )
    copy_verified(
        FAILED_CONSOLE,
        CHECKPOINT / "logs" / FAILED_CONSOLE.name,
        source_hashes[str(FAILED_CONSOLE.relative_to(ROOT))],
    )
    copy_verified(
        failed_raw,
        CHECKPOINT / "logs" / failed_raw.name,
        source_hashes[str(failed_raw.relative_to(ROOT))],
    )
    copy_verified(
        FAILED_CONFIG,
        CHECKPOINT / "configs" / FAILED_CONFIG.name,
        source_hashes[str(FAILED_CONFIG.relative_to(ROOT))],
    )
    write_json(CHECKPOINT / "population_ep18.json", population)
    for name, text in program_files.items():
        (CHECKPOINT / "workspace_boundary" / name).write_text(text, encoding="utf-8")
    shutil.copytree(prev_boundary / "profiles", CHECKPOINT / "workspace_boundary" / "profiles", symlinks=True)
    shutil.copytree(live_workspace, CHECKPOINT / "workspace_at_stop_partial_next_episode", symlinks=True)

    first_population = episodes[0].get("population_snapshot", [])
    initial_templates = [agent for agent in first_population if agent.get("id") in set(range(1, 7))]
    if [agent.get("id") for agent in initial_templates] != list(range(1, 7)):
        raise SystemExit("Could not recover the six original agent templates by id.")
    mas_state = {
        "episode_count": 18,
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
            "total_rewards": "Sum of raw-log episode reward totals for completed episodes 1-18 only.",
            "bankruptcy_count": "Sum of completed-episode bankruptcies in JSON.",
            "initial_population": "Original ids 1-6 recovered from episode-0 snapshots.",
        },
    }
    write_json(CHECKPOINT / "mas_state_ep18.json", mas_state)
    write_json(CHECKPOINT / "env_state_ep18.json", {
        "best_score_ever": last["best_score_ever"],
        "last_checkpoint_score": last["last_checkpoint_score"],
        "rollbacks_done": last["rollbacks_done"],
        "workspace": "workspace_boundary",
        "preserve_workspace_across_episodes": True,
        "volatile_code_executor_state": "not persisted by the original runtime; resumed as empty",
    })
    write_json(CHECKPOINT / "llm_usage_ep18.json", usage)

    episode_log_segments = [
        {
            "label": "B3_step5_seed3",
            "raw_log": str(prev_raw.relative_to(ROOT)),
            "raw_log_sha256": sha256(prev_raw),
            "completed_episodes": list(range(1, 18)),
        },
        {
            "label": FAILED_LABEL,
            "raw_log": str(failed_raw.relative_to(ROOT)),
            "raw_log_sha256": sha256(failed_raw),
            "completed_episodes": [18],
        },
    ]
    checkpoint_files = {
        str(path.relative_to(CHECKPOINT)): sha256(path)
        for path in sorted(CHECKPOINT.rglob("*"))
        if path.is_file()
    }
    manifest = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": 3,
        "model": "step-5",
        "api_base": "https://co.air-outer.com/v1",
        "status": "connection_error_after_18_completed_episodes_episode_19_incomplete",
        "completed_episodes": 18,
        "completed_episode_indices": list(range(18)),
        "resume_from_episode": 19,
        "resume_from_zero_based_index": 18,
        "target_episodes": 20,
        "partial_episode": {
            "episode": 19,
            "completed": False,
            "counted_in_results": False,
            "usage": "Present in failed-run counters but excluded from completed-episode usage and cost estimates; not estimated.",
        },
        "prior_checkpoint": str(PREV_CHECKPOINT.relative_to(ROOT)),
        "prior_checkpoint_manifest_sha256": sha256(prev_manifest_path),
        "episode_log_segments": episode_log_segments,
        "failed_run_metadata": str(FAILED_METADATA.relative_to(ROOT)),
        "failed_run_metadata_sha256": sha256(FAILED_METADATA),
        "failed_run_console_log_sha256_final": failed_console_current_hash,
        "failed_run_console_log_sha256_recorded_in_metadata": failed_console_recorded_hash,
        "failed_run_console_hash_note": console_hash_note,
        "failed_run_observed_usage_at_stop": metadata["usage"],
        "failed_run_observed_usage_note": "Includes partial episode 19; preserved as failure evidence only and excluded from completed-episode totals and cost estimates.",
        "source_sha256": source_hashes,
        "checkpoint_file_sha256": checkpoint_files,
        "workspace_boundary_sha256": tree_hashes(CHECKPOINT / "workspace_boundary"),
        "workspace_at_stop_sha256": tree_hashes(CHECKPOINT / "workspace_at_stop_partial_next_episode"),
        "live_program_matches_boundary_snapshot": {
            name: (live_workspace / name).read_text(encoding="utf-8") == text
            for name, text in program_files.items()
        },
        "population_agents": len(population),
        "llm_usage_completed_episodes_only": usage,
        "raw_log_evidence": {
            "completed_episodes_this_segment": 1,
            "cumulative_completed_episodes": 18,
            "read_timeout_lines": failed_text.count("Read timed out"),
            "http_429_retry_lines": len(re.findall(r"localhost 429, retry", failed_text)),
            "http_503_retry_lines": len(re.findall(r"localhost 503, retry", failed_text)),
            "all_retry_lines": len(re.findall(r"\[LLM\].*retry in", failed_text)),
            "connection_reset_lines": failed_text.count("Connection reset by peer"),
            "traceback_lines": failed_text.count("Traceback (most recent call last)"),
            "console_traceback_lines": FAILED_CONSOLE.read_text(encoding="utf-8").count("Traceback (most recent call last)"),
        },
        "limitations": prev_manifest["limitations"] + [
            "Episode-19 partial API usage is present in failed-run counters but excluded from completed-episode usage and cost estimates.",
            "The episode-18 boundary workspace is reconstructed from the completed episode-18 program snapshots and verified unchanged profile files; partial episode-19 verifier/pycache files are preserved only in workspace_at_stop_partial_next_episode.",
        ],
        "immutability": "This checkpoint directory must not be overwritten; resume writes new output and log files.",
    }
    write_json(CHECKPOINT / "resume_manifest.json", manifest)
    print(json.dumps({
        "checkpoint": str(CHECKPOINT),
        "seed": 3,
        "completed_episodes": 18,
        "resume_from_episode": 19,
        "population_agents": len(population),
        "usage_completed_episodes_only": usage,
        "failed_run_observed_usage_at_stop": metadata["usage"],
        "raw_log_evidence": manifest["raw_log_evidence"],
        "workspace_boundary_files": manifest["workspace_boundary_sha256"]["file_count"],
    }, indent=2))


if __name__ == "__main__":
    main()
