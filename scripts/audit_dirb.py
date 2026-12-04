#!/usr/bin/env python3
"""Recompute the CloudCast preprint's tables from completed JSONs and attempt logs."""

import hashlib
import json
from collections import defaultdict
from itertools import accumulate, combinations
from math import comb, isclose
from pathlib import Path
import re
from statistics import mean, median, stdev

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "dirB"
GROUPS = (
    "B0_no_evo",
    "B1_vanilla_eom",
    "B2_static_high_rent",
    "B3a_tax_only",
    "B3b_adaptive_rent_only",
    "B3_tax_adaptive_rent",
)
SEEDS = (1, 2, 3)
EPISODES = 20
SEED_COST = 1035
TARGET_COST = 930
TOKEN_BUDGET = 14_000_000

ATTEMPT_NAME = re.compile(r"dirB_(.+_seed[123])_\d{8}_\d{6}_\d+")
EPISODE_COMPLETE = re.compile(r"📊 Episode (\d+) \[TRAIN\] COMPLETE")
EPISODE_SUMMARY = re.compile(
    r"→ terminal_score=(\S+)  checkpoint_score=(\S+)  success=\S+"
    r"  pop=(\d+)  calls=(\d+)  cycle_tax=(\S+)"
)


def load_run(path):
    """Read a finalized run with exactly 20 consecutive episode records."""
    run = json.loads(path.read_text(encoding="utf-8"))
    episodes = run["episodes"]
    if (
        run.get("in_progress")
        or not run.get("population_final")
        or [e["episode"] for e in episodes] != list(range(EPISODES))
    ):
        raise ValueError(f"{path} is not a finalized {EPISODES}-episode run")
    return run


def cost(score):
    return SEED_COST * (1 - score)


def end_costs(scores):
    return [cost(score) for score in accumulate((0.0, *scores), max)][1:]


def first_breakthrough(costs):
    return next((i for i, value in enumerate(costs) if value < TARGET_COST), None)


def read_attempts():
    attempts = defaultdict(list)
    complete_logs = {}
    for path in sorted((ROOT / "logs").glob("dirB_*.log")):
        stem = ATTEMPT_NAME.fullmatch(path.stem)[1]
        raw = path.read_bytes()
        log = raw.decode("utf-8")
        episodes = [int(n) for n in EPISODE_COMPLETE.findall(log)]
        summaries = EPISODE_SUMMARY.findall(log)
        if episodes != list(range(1, len(summaries) + 1)):
            raise ValueError(f"Episode completions and summaries differ in {path.name}")
        finalized = f"💾 Wrote outputs/dirB/{stem}.json" in log
        if finalized:
            if stem in complete_logs or len(episodes) != EPISODES:
                raise ValueError(f"Inconsistent finalized log for {stem}: {path.name}")
            complete_logs[stem] = (log, summaries)
        prefix = end_costs([0.0 if row[0] == "None" else float(row[0]) for row in summaries])
        attempts[stem].append({
            "attempt": len(attempts[stem]) + 1,
            "log": path.name,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "complete_episodes": len(episodes),
            "http_402_mentions": log.count("402 Client Error"),
            "finalized": finalized,
            "ep5": prefix[4] if len(prefix) >= 5 else None,
            "best_observed_episode_end": prefix[-1] if prefix else None,
        })
    return attempts, complete_logs


def summarize_run(path, log, log_rows):
    run = load_run(path)
    es = run["episodes"]
    pop = len(run["population_final"])
    for e, row in zip(es, log_rows, strict=True):
        terminal, checkpoint, population, calls, tax = row
        observed = (terminal, checkpoint, int(population), int(calls))
        expected = (
            str(e["terminal_score"]),
            str(e["last_checkpoint_score"]),
            len(e["population_snapshot"]),
            e["llm_usage_episode"]["calls"],
        )
        if observed != expected or abs(float(tax) - e["cycle_tax_burned"]) > 0.00005001:
            raise ValueError(f"JSON and log disagree at {path.name}, episode {e['episode'] + 1}")

    end = es[-1]["llm_usage_cumulative"]
    for key in ("calls", "prompt_tokens", "completion_tokens", "total_tokens"):
        if sum(e["llm_usage_episode"][key] for e in es) != end[key]:
            raise ValueError(f"Cumulative {key} mismatch in {path.name}")
    if end["prompt_tokens"] + end["completion_tokens"] != end["total_tokens"]:
        raise ValueError(f"Token components disagree in {path.name}")

    gb = len(re.findall(r"(?m)^\s*🧬 SPAWNING: .* via GOOD BIRTH", log))
    bb = len(re.findall(r"(?m)^\s*💀 SPAWNING: .* via BAD BIRTH", log))
    fs = len(re.findall(r"(?m)^\s*🛡️ Role .*force-spawning", log))
    bk = sum(e["bankruptcies"] for e in es)
    if fs > bb or 6 + gb + bb - bk != pop or bk != log.count("💀 REMOVING "):
        raise ValueError(f"Population accounting failed in {path.name}")
    if len(es[-1]["population_snapshot"]) != pop:
        raise ValueError(f"Final population differs from the last episode snapshot in {path.name}")

    curve = end_costs([e["terminal_score"] for e in es])
    verifier_curve = [cost(max(0.0, e["best_score_ever"])) for e in es]
    differing_episodes = [
        i for i, (primary, verifier) in enumerate(zip(curve, verifier_curve), 1)
        if not isclose(primary, verifier, abs_tol=1e-9)
    ]
    milestone = first_breakthrough(curve)
    verifier_milestone = first_breakthrough(verifier_curve)
    budget_cost = min([SEED_COST, *(
        value for value, e in zip(curve, es)
        if e["llm_usage_cumulative"]["total_tokens"] <= TOKEN_BUDGET
    )])
    taxed_followup = [t for t, e in enumerate(es[:-2]) if e["cycle_events"] > 0]
    improved_after_tax = sum(curve[t + 2] < curve[t] - 1e-9 for t in taxed_followup)
    wealth = [a["wealth"] for a in run["population_final"]]
    return {
        "final": curve[-1],
        "ep5": curve[4],
        "ep20_last": cost(es[-1]["terminal_score"]),
        "all_verifier_best": verifier_curve[-1],
        "all_verifier_breakthrough_episode": None if verifier_milestone is None else verifier_milestone + 1,
        "all_verifier_differing_episodes": differing_episodes,
        "best_at_14m_tokens": budget_cost,
        "breakthrough": None if milestone is None else {
            "episode": milestone + 1,
            "cost": curve[milestone],
            "episode_end_calls": es[milestone]["llm_usage_cumulative"]["calls"],
        },
        "population": pop,
        "bankruptcies": bk,
        "good_births": gb,
        "bad_births": bb,
        "forced_repairs": fs,
        "calls": end["calls"],
        "tokens": end["total_tokens"],
        "prompt_tokens": end["prompt_tokens"],
        "cycle_events": sum(e["cycle_events"] for e in es),
        "tax_burned": sum(e["cycle_tax_burned"] for e in es),
        "taxed_episodes_with_full_followup": len(taxed_followup),
        "improvements_after_tax": improved_after_tax,
        "peak_rent": max(e["effective_rent"] for e in es),
        "max_reward_stagnation": max(e["stagnation_streak"] for e in es),
        "final_wealth_range": [min(wealth), max(wealth)],
    }


def summary_stats(rows, key):
    values = [row[key] for row in rows]
    return {
        "mean": mean(values),
        "sample_sd": stdev(values),
        "median": median(values),
        "range": [min(values), max(values)],
    }


def permutation(x, y):
    pooled = x + y
    observed = mean(x) - mean(y)
    assignments = list(combinations(range(len(pooled)), len(x)))
    tails = sum(
        abs(mean(pooled[i] for i in ix) - mean(pooled[i] for i in range(len(pooled)) if i not in ix))
        >= abs(observed) - 1e-9
        for ix in assignments
    )
    return {"mean_difference": observed, "median_difference": median(x) - median(y),
            "tail_count": tails, "p": tails / len(assignments)}


def main():
    attempts, complete_logs = read_attempts()
    groups = defaultdict(list)
    for group in GROUPS:
        for seed in SEEDS:
            stem = f"{group}_seed{seed}"
            path = OUT_DIR / f"{stem}.json"
            stats = summarize_run(path, *complete_logs[stem])
            stats["run"] = stem
            stats["json_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            config = OUT_DIR / "tmp_configs" / path.name
            if config.is_file():
                stats["runtime_config_sha256"] = hashlib.sha256(config.read_bytes()).hexdigest()
            groups[group.split("_", 1)[0]].append(stats)
    if len(complete_logs) != len(GROUPS) * len(SEEDS):
        raise ValueError("Unexpected number of finalized logs")

    summaries = {}
    for group, rows in groups.items():
        keys = ("final", "ep5", "ep20_last", "all_verifier_best", "best_at_14m_tokens",
                "population", "bankruptcies", "calls", "tokens", "tax_burned", "cycle_events",
                "good_births", "bad_births", "forced_repairs")
        totals = {k: sum(r[k] for r in rows) for k in ("calls", "tokens", "prompt_tokens")}
        summaries[group] = {
            **{key: summary_stats(rows, key) for key in keys},
            "breakthroughs": sum(r["breakthrough"] is not None for r in rows),
            "total_tokens": totals["tokens"],
            "tokens_per_call": totals["tokens"] / totals["calls"],
            "input_token_share": totals["prompt_tokens"] / totals["tokens"],
            "improvements_after_tax": sum(r["improvements_after_tax"] for r in rows),
            "taxed_episodes_with_full_followup": sum(r["taxed_episodes_with_full_followup"] for r in rows),
        }
    tests = {
        f"B3 vs {group}, {metric}": permutation(
            [r[metric] for r in groups["B3"]], [r[metric] for r in groups[group]]
        )
        for group in ("B1", "B2", "B0")
        for metric in ("final", "ep5")
    }
    print(json.dumps({
        "attempts": attempts,
        "runs": groups,
        "group_summaries": summaries,
        "permutation_tests": tests,
        "fisher_3_of_3_vs_0_of_3": 2 / comb(6, 3),
    }, indent=2))


if __name__ == "__main__":
    main()

