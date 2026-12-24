#!/usr/bin/env python3
"""Audit raw Step-5 B3 replication logs and compute log-derived statistics."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from statistics import mean, median, stdev

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "step5_replication"
BASE_CONFIG = ROOT / "global_configs" / "dirB_B3_tax_adaptive_rent.json"
ALLOWED_DIFF_KEYS = {"profile", "run.output", "run.num_episodes", "model.name", "model.api_base"}
EPISODE_COMPLETE = re.compile(r"📊 Episode (\d+) \[TRAIN\] COMPLETE")
EPISODE_SUMMARY = re.compile(
    r"→ terminal_score=(\S+)  checkpoint_score=(\S+)  success=\S+"
    r"  pop=(\d+)  calls=(\d+)  cycle_tax=(\S+)"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cost(score: float) -> float:
    return 1035.0 * (1.0 - score)


def retry_evidence(text: str) -> dict[str, int]:
    return {
        "http_402_mentions": text.count("402 Client Error"),
        "read_timeout_lines": text.count("Read timed out"),
        "http_429_retry_lines": len(re.findall(r"localhost 429, retry", text)),
        "http_503_retry_lines": len(re.findall(r"localhost 503, retry", text)),
        "all_retry_lines": len(re.findall(r"\[LLM\].*retry in", text)),
        "traceback_lines": text.count("Traceback (most recent call last)"),
    }


def align_episode_rows(episodes: list[dict], rows: list[tuple[str, ...]], label: str) -> None:
    if len(rows) != len(episodes):
        raise ValueError(f"Raw-log summary count mismatch: {label}")
    for episode, row in zip(episodes, rows, strict=True):
        terminal, checkpoint, population, calls, tax = row
        observed = (terminal, checkpoint, int(population), int(calls))
        expected = (
            str(episode["terminal_score"]),
            str(episode["last_checkpoint_score"]),
            len(episode["population_snapshot"]),
            episode["llm_usage_episode"]["calls"],
        )
        if observed != expected or abs(float(tax) - episode["cycle_tax_burned"]) > 0.00005001:
            raise ValueError(f"JSON/log mismatch: {label}, episode {episode['episode'] + 1}")


def verify_hash(path: Path, expected: str, label: str) -> None:
    if sha256(path) != expected:
        raise ValueError(f"{label} hash mismatch: {path}")


def find_source_artifact(manifest: dict, prefix: str, suffix: str) -> str:
    matches = [
        key for key in manifest["source_sha256"]
        if key.startswith(prefix) and key.endswith(suffix)
    ]
    if len(matches) != 1:
        raise ValueError(f"Cannot uniquely identify source artifact: {prefix}*{suffix}")
    return matches[0]


def find_checkpoint_artifact(manifest: dict, basename: str) -> str:
    matches = [key for key in manifest["checkpoint_file_sha256"] if Path(key).name == basename]
    if len(matches) != 1:
        raise ValueError(f"Cannot uniquely identify checkpoint artifact: {basename}")
    return matches[0]


def audit_resumed_run(path: Path, metadata: dict, expected_episodes: int = 20) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    episodes = payload["episodes"]
    if [e["episode"] for e in episodes] != list(range(expected_episodes)):
        raise ValueError(f"Episode sequence mismatch: {path}")
    if payload.get("in_progress") or not payload.get("population_final"):
        raise ValueError(f"Run is not finalized: {path}")
    if not metadata.get("finalized") or metadata.get("returncode") != 0:
        raise ValueError(f"Resume metadata is not successful/finalized: {path}")
    if len(metadata["raw_logs"]) != 1:
        raise ValueError(f"Expected one resume raw internal log: {path}")

    checkpoint = ROOT / metadata["resumed_from_checkpoint"]
    manifest = json.loads((checkpoint / "resume_manifest.json").read_text(encoding="utf-8"))
    completed = int(manifest["completed_episodes"])
    if metadata.get("resume_from_episode") != completed + 1:
        raise ValueError(f"Resume boundary mismatch: {path}")
    if manifest.get("target_episodes") != expected_episodes:
        raise ValueError(f"Checkpoint target mismatch: {checkpoint}")

    source_rel = find_source_artifact(manifest, "outputs/step5_replication/B3", ".json")
    source_path = ROOT / source_rel
    source_hash = manifest["source_sha256"][source_rel]
    verify_hash(source_path, source_hash, "Source output")
    checkpoint_source_rel = find_checkpoint_artifact(manifest, source_path.name)
    verify_hash(checkpoint / checkpoint_source_rel, manifest["checkpoint_file_sha256"][checkpoint_source_rel], "Checkpoint source output")
    source_payload = json.loads(source_path.read_text(encoding="utf-8"))
    if source_payload["episodes"] != episodes[:completed]:
        raise ValueError(f"Resumed output changed pre-checkpoint episodes: {path}")

    source_raw_rel = find_source_artifact(manifest, "logs/", ".log")
    source_console_rel = find_source_artifact(manifest, "outputs/", "_console.log")
    source_config_rel = find_source_artifact(manifest, "outputs/step5_replication/configs/", ".json")
    for rel in (source_raw_rel, source_console_rel, source_config_rel):
        verify_hash(ROOT / rel, manifest["source_sha256"][rel], "Source artifact")
        checkpoint_rel = find_checkpoint_artifact(manifest, Path(rel).name)
        verify_hash(checkpoint / checkpoint_rel, manifest["checkpoint_file_sha256"][checkpoint_rel], "Checkpoint artifact")

    source_raw = ROOT / source_raw_rel
    resume_raw = ROOT / metadata["raw_logs"][0]
    resume_text = resume_raw.read_text(encoding="utf-8")
    segment_specs = manifest.get("episode_log_segments") or [
        {
            "label": path.stem,
            "raw_log": source_raw_rel,
            "raw_log_sha256": manifest["source_sha256"][source_raw_rel],
            "completed_episodes": list(range(1, completed + 1)),
        }
    ]
    source_completions: list[int] = []
    source_rows: list[tuple[str, ...]] = []
    source_texts: list[str] = []
    source_segment_reports: list[dict] = []
    for spec in segment_specs:
        segment_raw = ROOT / spec["raw_log"]
        verify_hash(segment_raw, spec["raw_log_sha256"], "Source episode-log segment")
        segment_text = segment_raw.read_text(encoding="utf-8")
        segment_completions = [int(n) for n in EPISODE_COMPLETE.findall(segment_text)]
        if segment_completions != spec["completed_episodes"]:
            raise ValueError(f"Source segment episode completions mismatch: {segment_raw}")
        segment_rows = EPISODE_SUMMARY.findall(segment_text)
        if len(segment_rows) != len(segment_completions):
            raise ValueError(f"Source segment summary count mismatch: {segment_raw}")
        source_completions.extend(segment_completions)
        source_rows.extend(segment_rows)
        source_texts.append(segment_text)
        source_segment_reports.append({
            "label": spec["label"],
            "raw_log": str(segment_raw.relative_to(ROOT)),
            "raw_log_sha256": sha256(segment_raw),
            "completed_episodes": spec["completed_episodes"],
            **retry_evidence(segment_text),
        })
    source_text = "\n".join(source_texts)
    resume_completions = [int(n) for n in EPISODE_COMPLETE.findall(resume_text)]
    if source_completions != list(range(1, completed + 1)):
        raise ValueError(f"Source raw-log episode completions mismatch: {path}")
    if resume_completions != list(range(completed + 1, expected_episodes + 1)):
        raise ValueError(f"Resume raw-log episode completions mismatch: {resume_raw}")
    resume_rows = EPISODE_SUMMARY.findall(resume_text)
    align_episode_rows(episodes[:completed], source_rows, f"source segments for {path}")
    align_episode_rows(episodes[completed:], resume_rows, str(resume_raw))

    usage = episodes[-1]["llm_usage_cumulative"]
    for key in ("calls", "prompt_tokens", "completion_tokens", "total_tokens"):
        if sum(e["llm_usage_episode"][key] for e in episodes) != usage[key]:
            raise ValueError(f"Cumulative usage mismatch: {path}, {key}")
    if usage["prompt_tokens"] + usage["completion_tokens"] != usage["total_tokens"]:
        raise ValueError(f"Token components mismatch: {path}")
    baseline = episodes[completed - 1]["llm_usage_cumulative"]
    if metadata.get("usage_before_resume") != baseline:
        raise ValueError(f"Resume usage baseline mismatch: {path}")
    if metadata.get("usage") != usage:
        raise ValueError(f"Resume final usage mismatch: {path}")

    verify_hash(path, metadata["output_sha256"], "Resume output")
    verify_hash(resume_raw, metadata["raw_log_sha256"][metadata["raw_logs"][0]], "Resume raw log")
    console_log = ROOT / metadata["console_log"]
    verify_hash(console_log, metadata["console_log_sha256"], "Resume console log")
    config_path = ROOT / metadata["config"]
    verify_hash(config_path, metadata["config_sha256"], "Resume config")
    validate_config_delta(json.loads((ROOT / source_config_rel).read_text(encoding="utf-8")))
    validate_config_delta(json.loads(config_path.read_text(encoding="utf-8")))

    final_population_log = re.findall(r"Population: (\d+) agents", resume_text)
    if not final_population_log or int(final_population_log[-1]) != len(payload["population_final"]):
        raise ValueError(f"Final population mismatch: {path}")

    progress_path = OUT_DIR / "progress" / f"{path.stem}.jsonl"
    if not progress_path.is_file():
        raise ValueError(f"Missing resume progress JSONL: {progress_path}")
    progress_rows = [json.loads(line) for line in progress_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if [row["episode"] for row in progress_rows] != list(range(completed + 1, expected_episodes + 1)):
        raise ValueError(f"Resume progress episode sequence mismatch: {progress_path}")
    for row, episode in zip(progress_rows, episodes[completed:], strict=True):
        if row["terminal_score"] != episode["terminal_score"]:
            raise ValueError(f"Resume progress score mismatch: episode {row['episode']}")
        if row["episode_calls"] != episode["llm_usage_episode"]["calls"]:
            raise ValueError(f"Resume progress calls mismatch: episode {row['episode']}")
        if row["cumulative_usage"] != episode["llm_usage_cumulative"]:
            raise ValueError(f"Resume progress usage mismatch: episode {row['episode']}")
        if not row.get("interrupted_and_resumed") or row.get("partial_episode_usage_estimated") is not False:
            raise ValueError(f"Resume progress disclosure mismatch: episode {row['episode']}")

    terminal_costs = [cost(e["terminal_score"]) for e in episodes]
    verifier_costs = [cost(max(0.0, e["best_score_ever"])) for e in episodes]
    source_retries = retry_evidence(source_text)
    resume_retries = retry_evidence(resume_text)
    combined_retries = {key: source_retries[key] + resume_retries[key] for key in source_retries}
    resume_usage = {key: usage[key] - baseline[key] for key in usage}
    list_price = (usage["prompt_tokens"] * 7.0 + usage["completion_tokens"] * 20.0) / 1_000_000.0
    return {
        "label": path.stem,
        "seed": metadata["seed"],
        "episodes_completed": len(episodes),
        "final_cost": terminal_costs[-1],
        "ep5_cost": terminal_costs[4] if len(terminal_costs) >= 5 else None,
        "last_episode_cost": terminal_costs[-1],
        "all_verifier_best_cost": verifier_costs[-1],
        "breakthrough_episode": next((i + 1 for i, value in enumerate(terminal_costs) if value < 930.0), None),
        "final_population": len(payload["population_final"]),
        "bankruptcies": sum(e["bankruptcies"] for e in episodes),
        "calls": usage["calls"],
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "total_tokens": usage["total_tokens"],
        "wall_seconds": None,
        "wall_seconds_note": "Source-segment wall time was not persisted; only resume-segment wall time is exact.",
        "resume_wall_seconds": metadata["wall_seconds"],
        "list_price_cost_cny_estimate": list_price,
        "pricing_note": "Official StepFun list-price estimate from logged tokens; cached-input discounts not applied; not a billing statement.",
        **combined_retries,
        "per_episode_terminal_cost": terminal_costs,
        "interrupted_and_resumed": True,
        "partial_episode_excluded": metadata.get("partial_episode_excluded", completed + 1),
        "partial_episode_usage_estimated": False,
        "segments": {
            "source": {
                "completed_episodes": completed,
                "log_segments": source_segment_reports,
                "usage": baseline,
                "list_price_cost_cny_estimate": (baseline["prompt_tokens"] * 7.0 + baseline["completion_tokens"] * 20.0) / 1_000_000.0,
                **source_retries,
            },
            "resume": {
                "completed_episodes": expected_episodes - completed,
                "raw_log": str(resume_raw.relative_to(ROOT)),
                "raw_log_sha256": sha256(resume_raw),
                "usage": resume_usage,
                "wall_seconds": metadata["wall_seconds"],
                "list_price_cost_cny_estimate": (resume_usage["prompt_tokens"] * 7.0 + resume_usage["completion_tokens"] * 20.0) / 1_000_000.0,
                **resume_retries,
            },
        },
        "json_sha256": sha256(path),
        "console_log_sha256": sha256(console_log),
        "config_sha256": sha256(config_path),
        "raw_log_sha256": sha256(resume_raw),
        "source_raw_log_sha256s": [segment["raw_log_sha256"] for segment in source_segment_reports],
        "progress_jsonl_sha256": sha256(progress_path),
    }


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
        raise ValueError(f"Unexpected config changes: {sorted(unexpected)}")


def audit_run(path: Path, metadata: dict, expected_episodes: int) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    episodes = payload["episodes"]
    if [e["episode"] for e in episodes] != list(range(expected_episodes)):
        raise ValueError(f"Episode sequence mismatch: {path}")
    if payload.get("in_progress") or not payload.get("population_final"):
        raise ValueError(f"Run is not finalized: {path}")
    if len(metadata["raw_logs"]) != 1:
        raise ValueError(f"Expected one raw internal log: {path}")
    raw_log = ROOT / metadata["raw_logs"][0]
    text = raw_log.read_text(encoding="utf-8")
    completions = [int(n) for n in EPISODE_COMPLETE.findall(text)]
    rows = EPISODE_SUMMARY.findall(text)
    if completions != list(range(1, expected_episodes + 1)):
        raise ValueError(f"Raw-log episode completions mismatch: {raw_log}")
    if len(rows) != expected_episodes:
        raise ValueError(f"Raw-log summaries mismatch: {raw_log}")
    if "💾 Wrote outputs/step5_replication/" not in text:
        raise ValueError(f"Raw log has no final write marker: {raw_log}")
    for episode, row in zip(episodes, rows, strict=True):
        terminal, checkpoint, population, calls, tax = row
        observed = (terminal, checkpoint, int(population), int(calls))
        expected = (
            str(episode["terminal_score"]),
            str(episode["last_checkpoint_score"]),
            len(episode["population_snapshot"]),
            episode["llm_usage_episode"]["calls"],
        )
        if observed != expected or abs(float(tax) - episode["cycle_tax_burned"]) > 0.00005001:
            raise ValueError(f"JSON/log mismatch: {path}, episode {episode['episode'] + 1}")
    usage = episodes[-1]["llm_usage_cumulative"]
    for key in ("calls", "prompt_tokens", "completion_tokens", "total_tokens"):
        if sum(e["llm_usage_episode"][key] for e in episodes) != usage[key]:
            raise ValueError(f"Cumulative usage mismatch: {path}, {key}")
    if usage["prompt_tokens"] + usage["completion_tokens"] != usage["total_tokens"]:
        raise ValueError(f"Token components mismatch: {path}")
    if metadata["output_sha256"] != sha256(path):
        raise ValueError(f"Output hash mismatch: {path}")
    if metadata["raw_log_sha256"][metadata["raw_logs"][0]] != sha256(raw_log):
        raise ValueError(f"Raw-log hash mismatch: {raw_log}")
    console_log = ROOT / metadata["console_log"]
    if metadata["console_log_sha256"] != sha256(console_log):
        raise ValueError(f"Console-log hash mismatch: {console_log}")
    config_path = ROOT / metadata["config"]
    if metadata["config_sha256"] != sha256(config_path):
        raise ValueError(f"Config hash mismatch: {config_path}")
    validate_config_delta(json.loads(config_path.read_text(encoding="utf-8")))
    final_population_log = re.findall(r"Population: (\d+) agents", text)
    if not final_population_log or int(final_population_log[-1]) != len(payload["population_final"]):
        raise ValueError(f"Final population mismatch: {path}")
    terminal_costs = [cost(e["terminal_score"]) for e in episodes]
    verifier_costs = [cost(max(0.0, e["best_score_ever"])) for e in episodes]
    return {
        "label": path.stem,
        "seed": metadata["seed"],
        "episodes_completed": len(episodes),
        "final_cost": terminal_costs[-1],
        "ep5_cost": terminal_costs[4] if len(terminal_costs) >= 5 else None,
        "last_episode_cost": terminal_costs[-1],
        "all_verifier_best_cost": verifier_costs[-1],
        "breakthrough_episode": next(
            (i + 1 for i, value in enumerate(terminal_costs) if value < 930.0), None
        ),
        "final_population": len(payload["population_final"]),
        "bankruptcies": sum(e["bankruptcies"] for e in episodes),
        "calls": usage["calls"],
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "total_tokens": usage["total_tokens"],
        "wall_seconds": metadata["wall_seconds"],
        "list_price_cost_cny_estimate": metadata["list_price_cost_cny_estimate"],
        "http_402_mentions": text.count("402 Client Error"),
        "read_timeout_lines": text.count("Read timed out"),
        "http_429_retry_lines": len(re.findall(r"localhost 429, retry", text)),
        "http_503_retry_lines": len(re.findall(r"localhost 503, retry", text)),
        "all_retry_lines": len(re.findall(r"\[LLM\].*retry in", text)),
        "traceback_lines": text.count("Traceback (most recent call last)"),
        "per_episode_terminal_cost": terminal_costs,
        "json_sha256": sha256(path),
        "console_log_sha256": sha256(console_log),
        "config_sha256": sha256(config_path),
        "raw_log_sha256": sha256(raw_log),
    }


def stats(rows: list[dict], key: str) -> dict:
    values = [row.get(key) for row in rows if row.get(key) is not None]
    if not values:
        return {"mean": None, "sample_sd": None, "median": None, "range": None}
    return {
        "mean": mean(values),
        "sample_sd": stdev(values) if len(values) > 1 else None,
        "median": median(values),
        "range": [min(values), max(values)],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke", "resumed", "full"])
    args = parser.parse_args()
    rows: list[dict] = []
    if args.mode in {"smoke", "full"}:
        pattern = "B3_step5_seed*_smoke.json" if args.mode == "smoke" else "B3_step5_seed[123].json"
        for path in sorted(OUT_DIR.glob(pattern)):
            metadata_path = OUT_DIR / "metadata" / f"{path.stem}.json"
            if not metadata_path.is_file():
                continue
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if not metadata.get("finalized"):
                continue
            expected = 1 if args.mode == "smoke" else 20
            rows.append(audit_run(path, metadata, expected))
    if args.mode in {"resumed", "full"}:
        for path in sorted(OUT_DIR.glob("B3_step5_seed*_resume_ep*.json")):
            metadata_path = OUT_DIR / "metadata" / f"{path.stem}.json"
            if not metadata_path.is_file():
                continue
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if not metadata.get("finalized"):
                continue
            rows.append(audit_resumed_run(path, metadata, 20))
    if not rows:
        raise SystemExit("No matching finalized runs found.")
    rows.sort(key=lambda row: row["seed"])
    if args.mode == "full" and len(rows) != 3:
        raise SystemExit(f"Full audit requires 3 finalized seeds; found {len(rows)}.")
    report = {
        "mode": args.mode,
        "model": "step-5",
        "n_completed": len(rows),
        "runs": rows,
        "summary": {
            key: stats(rows, key)
            for key in (
                "final_cost", "ep5_cost", "all_verifier_best_cost", "final_population",
                "bankruptcies", "calls", "prompt_tokens", "completion_tokens", "total_tokens",
                "wall_seconds", "resume_wall_seconds", "list_price_cost_cny_estimate",
            )
        },
        "breakthroughs": sum(r["breakthrough_episode"] is not None for r in rows),
        "total_calls": sum(r["calls"] for r in rows),
        "total_tokens": sum(r["total_tokens"] for r in rows),
        "total_list_price_cost_cny_estimate": sum(r["list_price_cost_cny_estimate"] for r in rows),
    }
    destination = OUT_DIR / f"audit_{args.mode}.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
