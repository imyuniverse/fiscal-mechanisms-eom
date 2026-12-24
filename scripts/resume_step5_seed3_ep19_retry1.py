#!/usr/bin/env python3
"""Retry seed 3 episodes 19-20 from the immutable episode-18 checkpoint.

The previous episode-19 attempt failed with a network ConnectionError and is
excluded. This retry writes new artifacts and never overwrites the failed run.
Default mode is an offline preflight and makes no API calls. Actual execution
requires --execute, PYTHONHASHSEED=3, and a credential in STEP_API_KEY or
LOCALHOST_API_KEY. Credentials are never read from or written to files.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from hayekmas.adapters.cloudcast.agent import CloudcastAgent
from hayekmas.adapters.cloudcast.runtime import (  # noqa: E402
    _build_llm_client,
    _create_env,
    _make_bad_birth_factory,
    _make_good_birth_factory,
    _maybe_render_curve_html,
    load_runtime_config,
)
from hayekmas.adapters.cloudcast.task import load_cloudcast_task  # noqa: E402
from hayekmas.base.agent import set_agent_id_counter  # noqa: E402
from hayekmas.base.mas import HayekMAS  # noqa: E402
from hayekmas.utils.logger import logger  # noqa: E402

OUT_DIR = ROOT / "outputs" / "step5_replication"
CHECKPOINT = OUT_DIR / "checkpoints" / "seed3_ep18"
BASE_CONFIG = ROOT / "global_configs" / "dirB_B3_tax_adaptive_rent.json"
LABEL = "B3_step5_seed3_resume_ep19_retry1"
OUTPUT = OUT_DIR / f"{LABEL}.json"
CONFIG_OUT = OUT_DIR / "configs" / f"{LABEL}.json"
CONSOLE_LOG = OUT_DIR / "logs" / f"{LABEL}_console.log"
METADATA = OUT_DIR / "metadata" / f"{LABEL}.json"
WORKSPACE = OUT_DIR / "resume_workspaces" / LABEL
PREFLIGHT = OUT_DIR / "preflight_seed3_resume_ep19_retry1.json"
PROGRESS = OUT_DIR / "progress" / f"{LABEL}.jsonl"
USAGE_KEYS = ("calls", "prompt_tokens", "completion_tokens", "total_tokens")
ALLOWED_DIFF_KEYS = {
    "profile",
    "run.output",
    "run.num_episodes",
    "model.name",
    "model.api_base",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def validate_config_delta(cfg: dict[str, Any]) -> None:
    base = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    diffs: set[str] = set()

    def walk(a: Any, b: Any, prefix: str = "") -> None:
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(set(a) | set(b)):
                walk(a.get(key), b.get(key), f"{prefix}.{key}" if prefix else key)
        elif a != b:
            diffs.add(prefix)

    walk(base, cfg)
    unexpected = diffs - ALLOWED_DIFF_KEYS
    if unexpected:
        raise RuntimeError(f"Unexpected experimental config changes: {sorted(unexpected)}")


def verify_checkpoint() -> dict[str, Any]:
    manifest_path = CHECKPOINT / "resume_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("completed_episodes") != 18 or manifest.get("resume_from_episode") != 19:
        raise RuntimeError("Checkpoint is not the expected episode-18 boundary.")
    for rel, expected in manifest["checkpoint_file_sha256"].items():
        actual = sha256(CHECKPOINT / rel)
        if actual != expected:
            raise RuntimeError(f"Checkpoint hash mismatch: {rel}")
    for key, directory in (
        ("workspace_boundary_sha256", "workspace_boundary"),
        ("workspace_at_stop_sha256", "workspace_at_stop_partial_next_episode"),
    ):
        for rel, expected in manifest[key]["files"].items():
            actual = sha256(CHECKPOINT / directory / rel)
            if actual != expected:
                raise RuntimeError(f"Checkpoint workspace hash mismatch: {directory}/{rel}")
    return manifest


def prepare_config() -> dict[str, Any]:
    cfg = json.loads((CHECKPOINT / "configs" / "B3_step5_seed3_resume_ep18_20.json").read_text(encoding="utf-8"))
    cfg["profile"] = LABEL
    cfg["run"]["output"] = str(OUTPUT.relative_to(ROOT))
    if cfg["run"]["num_episodes"] != 20:
        raise RuntimeError("Checkpoint config does not target 20 episodes.")
    validate_config_delta(cfg)
    return cfg


def restore_agent(data: dict[str, Any], backbone: Any) -> CloudcastAgent:
    agent = CloudcastAgent.deserialize(data, backbone_llm=backbone, logger=logger)
    agent.wakeup_llm = backbone
    agent.root_ancestor_class = data.get("root_ancestor_class", agent.__class__.__name__)
    agent.father_agent_id = data.get("father_agent_id", agent.id)
    agent.father_agent_name = data.get("father_agent_name", agent.name)
    agent.parent_agent_id = data.get("parent_agent_id")
    agent.parent_agent_name = data.get("parent_agent_name")
    agent.spawn_method = data.get("spawn_method", "initial")
    agent.tasks_lived = int(data.get("tasks_lived", 0))
    agent.bankruptcy_episode = data.get("bankruptcy_episode")
    agent.recent_failure_trace = data.get("recent_failure_trace", "")
    agent.recent_failure_task = data.get("recent_failure_task", "")
    agent.recent_failure_answer = data.get("recent_failure_answer", "")
    agent._parent_trainable_prompt = data.get("parent_trainable_prompt")
    if agent.serialize() != data:
        raise RuntimeError(f"Agent round-trip mismatch for id={data.get('id')}")
    return agent


def build_state(cfg: dict[str, Any], workspace: Path) -> tuple[HayekMAS, Any, Any, dict[str, Any]]:
    runtime_cfg = load_runtime_config(cfg)
    llm_client = _build_llm_client(runtime_cfg)
    backbone = llm_client.as_callable()
    task = load_cloudcast_task(runtime_cfg.run.task_dir)

    mas_config = deepcopy(runtime_cfg.mas)
    mas_config.terminal.candidate_agent_tags = ("terminal",)
    mas = HayekMAS(config=mas_config)
    state = json.loads((CHECKPOINT / "mas_state_ep18.json").read_text(encoding="utf-8"))
    for data in state["population"]:
        mas.population.add_agent(restore_agent(data, backbone))
    set_agent_id_counter(int(state["max_agent_id"]) + 1)

    by_id = {agent.id: agent for agent in mas.population.get_all()}
    initial: list[Any] = []
    for data in state["initial_population"]:
        initial.append(by_id.get(data["id"]) or restore_agent(data, backbone))
    mas._initial_agents = initial
    mas.episode_count = int(state["episode_count"])
    mas.total_rewards = float(state["total_rewards"])
    mas.bankruptcy_count = int(state["bankruptcy_count"])
    mas.stagnation_streak = int(state["stagnation_streak"])
    mas._last_episode_cycle_tax_burned = float(state["last_episode_cycle_tax_burned"])
    mas._last_episode_cycle_events = int(state["last_episode_cycle_events"])
    mas._last_effective_rent = float(state["last_effective_rent"])
    mas.set_agent_factory(
        birth_good_agent=_make_good_birth_factory(llm_client, mas_config.engine.initial_wealth),
        birth_bad_agent=_make_bad_birth_factory(llm_client, mas_config.engine.initial_wealth),
    )
    mas.train()

    env = _create_env(task, runtime_cfg)
    generated_workspace = env.workspace_dir
    env.workspace_dir = workspace
    env.keep_workspace = True
    env_state = json.loads((CHECKPOINT / "env_state_ep18.json").read_text(encoding="utf-8"))
    env._best_score_ever = float(env_state["best_score_ever"])
    env._last_checkpoint_score = float(env_state["last_checkpoint_score"])
    env._rollbacks_done = int(env_state["rollbacks_done"])
    env._last_verifier_had_error = False
    env._code_executor_state = {}
    if generated_workspace is not None and generated_workspace != workspace and generated_workspace.exists():
        shutil.rmtree(generated_workspace)

    usage = json.loads((CHECKPOINT / "llm_usage_ep18.json").read_text(encoding="utf-8"))
    if set(usage) != set(USAGE_KEYS):
        raise RuntimeError("Checkpoint usage schema mismatch.")
    llm_client.usage_stats = dict(usage)
    return mas, env, llm_client, state


def snapshot_population(mas: HayekMAS) -> list[dict[str, Any]]:
    return [agent.serialize() for agent in mas.population.get_all()]


def preflight() -> dict[str, Any]:
    manifest = verify_checkpoint()
    cfg = prepare_config()
    cfg["model"]["api_key"] = "offline-preflight-no-api-calls"
    with tempfile.TemporaryDirectory(prefix="seed3_resume_preflight_", dir=OUT_DIR) as temp:
        workspace = Path(temp) / "workspace"
        shutil.copytree(CHECKPOINT / "workspace_boundary", workspace)
        mas, env, llm_client, state = build_state(cfg, workspace)
        report = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "checkpoint": str(CHECKPOINT),
            "checkpoint_hashes_verified": True,
            "config_delta_validated": True,
            "api_calls_made": 0,
            "completed_episodes": mas.episode_count,
            "resume_from_episode": mas.episode_count + 1,
            "population_agents": len(mas.population),
            "initial_templates": len(mas._initial_agents),
            "max_agent_id": state["max_agent_id"],
            "bankruptcy_count": mas.bankruptcy_count,
            "stagnation_streak": mas.stagnation_streak,
            "total_rewards": mas.total_rewards,
            "usage_baseline": dict(llm_client.usage_stats),
            "workspace_files": sorted(
                str(path.relative_to(workspace)) for path in workspace.rglob("*") if path.is_file()
            ),
            "limitations": manifest["limitations"],
            "ready_for_explicit_execution": True,
        }
        env.cleanup()
    write_json(PREFLIGHT, report)
    return report


def execute() -> dict[str, Any]:
    if os.environ.get("PYTHONHASHSEED") != "3":
        raise RuntimeError("Execute with PYTHONHASHSEED=3 to match the original run environment.")
    key = os.environ.get("STEP_API_KEY") or os.environ.get("LOCALHOST_API_KEY")
    if not key:
        raise RuntimeError("No credential in STEP_API_KEY/LOCALHOST_API_KEY; refusing file fallback.")
    # CONSOLE_LOG is created by main() before execute() runs; main() already
    # refused to overwrite it, so it is excluded here.
    for path in (OUTPUT, CONFIG_OUT, METADATA, WORKSPACE, PROGRESS):
        if path.exists():
            raise RuntimeError(f"Refusing to overwrite resume artifact: {path}")

    manifest = verify_checkpoint()
    cfg = prepare_config()
    cfg["model"]["api_key"] = key
    write_json(CONFIG_OUT, {**cfg, "model": {**cfg["model"], "api_key": None}})
    WORKSPACE.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(CHECKPOINT / "workspace_boundary", WORKSPACE, symlinks=True)

    runtime_cfg = load_runtime_config(cfg)
    logger.configure(verbose=True, log_dir="logs", profile=LABEL)
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.monotonic()
    returncode = 1
    error_type = None
    error_message = None
    mas, env, llm_client, state = build_state(cfg, WORKSPACE)
    source = json.loads((CHECKPOINT / "B3_step5_seed3_resume_ep18_20_ep0_17.json").read_text(encoding="utf-8"))
    episode_metrics = deepcopy(source["episodes"])
    prev_usage = dict(llm_client.usage_stats)

    def write_progress() -> None:
        OUTPUT.write_text(
            json.dumps(
                {"task": source["task"], "episodes": episode_metrics, "in_progress": True},
                indent=2,
                ensure_ascii=True,
            ),
            encoding="utf-8",
        )
        _maybe_render_curve_html(OUTPUT, source["task"])

    try:
        for ep_index in range(18, 20):
            logger.log(f"\n{'█' * 70}\n📋 Episode {ep_index + 1}/20 [RESUMED FROM EPISODE 18; PARTIAL EP19 EXCLUDED]\n{'─' * 70}")
            mas.run_one_episode(env)
            metrics = env.build_episode_metrics()
            metrics["population_snapshot"] = snapshot_population(mas)
            mas_m = mas.last_episode_metrics or {}
            for name in (
                "bankruptcies",
                "cycle_tax_burned",
                "cycle_events",
                "stagnation_streak",
                "effective_rent",
                "wealth_highest",
                "wealth_average",
                "wealth_lowest",
                "step_count",
            ):
                if name in mas_m:
                    metrics[name] = mas_m[name]
            cur_usage = dict(llm_client.usage_stats)
            metrics["llm_usage_cumulative"] = cur_usage
            metrics["llm_usage_episode"] = {
                name: cur_usage.get(name, 0) - prev_usage.get(name, 0) for name in USAGE_KEYS
            }
            prev_usage = cur_usage
            episode_metrics.append({"episode": ep_index, **metrics})
            logger.log(
                f"   → terminal_score={metrics.get('terminal_score')}  "
                f"checkpoint_score={metrics.get('last_checkpoint_score')}  "
                f"success={metrics.get('task_completed')}  "
                f"pop={len(metrics['population_snapshot'])}  "
                f"calls={metrics['llm_usage_episode']['calls']}  "
                f"cycle_tax={metrics.get('cycle_tax_burned', 0.0):.4f}"
            )
            write_progress()
            PROGRESS.parent.mkdir(parents=True, exist_ok=True)
            progress_row = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "episode": ep_index + 1,
                "terminal_score": metrics.get("terminal_score"),
                "terminal_cost": 1035.0 * (1.0 - metrics.get("terminal_score")),
                "population": len(metrics["population_snapshot"]),
                "episode_calls": metrics["llm_usage_episode"]["calls"],
                "cumulative_usage": cur_usage,
                "interrupted_and_resumed": True,
                "partial_episode_usage_estimated": False,
            }
            with PROGRESS.open("a", encoding="utf-8") as progress_handle:
                progress_handle.write(json.dumps(progress_row, ensure_ascii=True) + "\n")
        OUTPUT.write_text(
            json.dumps(
                {
                    "task": source["task"],
                    "episodes": episode_metrics,
                    "population_final": [
                        {
                            "name": agent.name,
                            "role": agent.role,
                            "wealth": agent.wealth,
                            "type": agent.__class__.__name__,
                        }
                        for agent in mas.population.get_all()
                    ],
                },
                indent=2,
                ensure_ascii=True,
            ),
            encoding="utf-8",
        )
        _maybe_render_curve_html(OUTPUT, source["task"])
        returncode = 0
    except Exception as exc:  # noqa: BLE001
        error_type = type(exc).__name__
        error_message = str(exc)
        traceback.print_exc()
    finally:
        env.cleanup()
        logger.close()
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:
                pass

    elapsed = time.monotonic() - started
    raw_logs = sorted((ROOT / "logs").glob(f"{LABEL}_*.log"))
    metadata = {
        "label": LABEL,
        "model": "step-5",
        "api_base": "https://co.air-outer.com/v1",
        "seed": 3,
        "resumed_from_checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "resume_from_episode": 19,
        "interrupted_and_resumed": True,
        "partial_episode_excluded": 19,
        "partial_episode_usage_estimated": False,
        "resume_chain": ["B3_step5_seed3_resume_ep18_20", "B3_step5_seed3_resume_ep19_20", LABEL],
        "prior_failed_attempts": ["B3_step5_seed3_resume_ep19_20"],
        "target_episodes": 20,
        "started_at_utc": started_at,
        "wall_seconds": elapsed,
        "returncode": returncode,
        "error_type": error_type,
        "error_message": error_message,
        "output": str(OUTPUT.relative_to(ROOT)),
        "output_sha256": sha256(OUTPUT) if OUTPUT.is_file() else None,
        "config": str(CONFIG_OUT.relative_to(ROOT)),
        "config_sha256": sha256(CONFIG_OUT),
        "console_log": str(CONSOLE_LOG.relative_to(ROOT)),
        "console_log_sha256": sha256(CONSOLE_LOG) if CONSOLE_LOG.is_file() else None,
        "raw_logs": [str(path.relative_to(ROOT)) for path in raw_logs],
        "raw_log_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in raw_logs},
        "workspace": str(WORKSPACE.relative_to(ROOT)),
        "finalized": bool(
            OUTPUT.is_file()
            and json.loads(OUTPUT.read_text(encoding="utf-8")).get("population_final")
        ),
        "usage": dict(llm_client.usage_stats),
        "usage_before_resume": json.loads((CHECKPOINT / "llm_usage_ep18.json").read_text(encoding="utf-8")),
        "limitations": manifest["limitations"],
    }
    write_json(METADATA, metadata)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Offline verification only (default).")
    mode.add_argument("--execute", action="store_true", help="Run episodes 19-20 after explicit approval.")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CONSOLE_LOG.parent.mkdir(parents=True, exist_ok=True)
    METADATA.parent.mkdir(parents=True, exist_ok=True)
    if args.execute:
        # Mirror the original runner's console capture without overwriting any
        # existing seed-3 log. main() checks all artifacts before creating it.
        for path in (OUTPUT, CONFIG_OUT, CONSOLE_LOG, METADATA, WORKSPACE, PROGRESS):
            if path.exists():
                raise SystemExit(f"Refusing to overwrite resume artifact: {path}")
        with CONSOLE_LOG.open("x", encoding="utf-8") as console:
            original_stdout = sys.stdout
            original_stderr = sys.stderr
            sys.stdout = console
            sys.stderr = console
            try:
                result = execute()
            finally:
                sys.stdout = original_stdout
                sys.stderr = original_stderr
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result["returncode"] == 0 and result["finalized"] else 1)
    report = preflight()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
