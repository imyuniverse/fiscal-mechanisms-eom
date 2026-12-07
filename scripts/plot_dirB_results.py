#!/usr/bin/env python3
"""Aggregate Direction B (B0-B3) CloudCast ablation JSONs and render quick exploratory plots.

NOTE: This is an early exploratory plotting script. For official paper figures
and canonical statistics, use scripts/generate_paper_figures.py and
scripts/audit_dirb.py (sample standard deviation, ddof=1).
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

SEED_COST = 1035.0
OUT_DIR = Path("outputs/dirB")

GROUPS = [
    ("B0_no_evo", "B0: No Evolution", "#7f7f7f", "--"),
    ("B1_vanilla_eom", "B1: Vanilla EoM", "#1f77b4", "-"),
    ("B2_static_high_rent", "B2: Static High Rent (4x)", "#ff7f0e", "-."),
    ("B3a_tax_only", "B3a: Anti-Cycle Tax Only", "#9467bd", ":"),
    ("B3b_adaptive_rent_only", "B3b: Adaptive Rent Only", "#17becf", "--"),
    ("B3_tax_adaptive_rent", "B3: Anti-Cycle Tax + Adaptive Rent (Ours)", "#2ca02c", "-"),
]


def load_group_runs(prefix: str):
    paths = sorted(glob.glob(str(OUT_DIR / f"{prefix}_seed*.json")))
    runs = []
    for p in paths:
        data = json.loads(Path(p).read_text(encoding="utf-8"))
        eps = data.get("episodes") or []
        if not eps:
            continue
        best_cost_curve = []
        pop_curve = []
        cum_calls_curve = []
        cum_tokens_curve = []
        cum_bankrupt_curve = []
        cum_tax_curve = []

        best_score = 0.0
        cum_bankrupt = 0
        cum_tax = 0.0
        for e in eps:
            s = max(
                float(e.get("terminal_score") or 0.0),
                float(e.get("last_checkpoint_score") or 0.0),
            )
            best_score = max(best_score, s)
            best_cost_curve.append(SEED_COST * (1.0 - best_score))
            pop_curve.append(len(e.get("population_snapshot") or []))
            usage = e.get("llm_usage_cumulative") or {}
            cum_calls_curve.append(int(usage.get("calls") or 0))
            cum_tokens_curve.append(int(usage.get("total_tokens") or 0))
            cum_bankrupt += int(e.get("bankruptcies") or 0)
            cum_bankrupt_curve.append(cum_bankrupt)
            cum_tax += float(e.get("cycle_tax_burned") or 0.0)
            cum_tax_curve.append(cum_tax)

        runs.append(
            {
                "path": p,
                "best_cost": np.array(best_cost_curve, dtype=float),
                "pop": np.array(pop_curve, dtype=float),
                "calls": np.array(cum_calls_curve, dtype=float),
                "tokens": np.array(cum_tokens_curve, dtype=float),
                "bankruptcies": np.array(cum_bankrupt_curve, dtype=float),
                "tax": np.array(cum_tax_curve, dtype=float),
            }
        )
    return runs


def stack_padded(arrs):
    max_len = max(len(a) for a in arrs)
    padded = [np.pad(a, (0, max_len - len(a)), mode="edge") for a in arrs]
    return np.vstack(padded)


def main():
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150)
    summary_rows = []

    for prefix, label, color, ls in GROUPS:
        runs = load_group_runs(prefix)
        if not runs:
            continue
        cost_mat = stack_padded([r["best_cost"] for r in runs])
        pop_mat = stack_padded([r["pop"] for r in runs])
        calls_mat = stack_padded([r["calls"] for r in runs])
        tokens_mat = stack_padded([r["tokens"] for r in runs])
        bk_mat = stack_padded([r["bankruptcies"] for r in runs])

        xs = np.arange(1, cost_mat.shape[1] + 1)

        # Panel 1: Best Egress Cost vs Episode
        mean_c, std_c = cost_mat.mean(axis=0), cost_mat.std(axis=0, ddof=1)
        axes[0].plot(xs, mean_c, label=f"{label} (n={len(runs)})", color=color, linestyle=ls, lw=2)
        if len(runs) > 1:
            axes[0].fill_between(xs, mean_c - std_c, mean_c + std_c, color=color, alpha=0.15)

        # Panel 2: Population Size vs Episode
        mean_p, std_p = pop_mat.mean(axis=0), pop_mat.std(axis=0, ddof=1)
        axes[1].plot(xs, mean_p, label=label, color=color, linestyle=ls, lw=2)
        if len(runs) > 1:
            axes[1].fill_between(xs, mean_p - std_p, mean_p + std_p, color=color, alpha=0.15)

        # Panel 3: Best Cost vs Cumulative LLM Calls (Compute Efficiency)
        mean_calls = calls_mat.mean(axis=0)
        axes[2].plot(mean_calls, mean_c, label=label, color=color, linestyle=ls, lw=2)

        summary_rows.append(
            (
                label,
                len(runs),
                cost_mat[:, -1].mean(),
                cost_mat[:, -1].std(ddof=1),
                pop_mat[:, -1].mean(),
                bk_mat[:, -1].mean(),
                calls_mat[:, -1].mean(),
                tokens_mat[:, -1].mean() / 1e6,
            )
        )

    axes[0].axhline(673, color="black", linestyle=":", lw=1.2, label="Paper EoM Mean ($673)")
    axes[0].axhline(930, color="red", linestyle=":", lw=1.0, label="Paper OpenEvolve ($930)")
    axes[0].set_title("Best Egress Cost vs. Episode (Lower is Better)")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Best Total Cost ($)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Active Population Size (Zombie Bloat Control)")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Living Agents")
    axes[1].grid(alpha=0.3)

    axes[2].axhline(673, color="black", linestyle=":", lw=1.2)
    axes[2].set_title("Sample & API Efficiency: Cost vs. LLM Calls")
    axes[2].set_xlabel("Cumulative LLM API Calls")
    axes[2].set_ylabel("Best Total Cost ($)")
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig_path = OUT_DIR / "dirB_ablation_summary.png"
    fig.savefig(fig_path)
    print(f"Saved figure to: {fig_path}\n")

    print(f"{'Group':42s} | {'n':>2s} | {'Final Cost ($)':>15s} | {'Final Pop':>9s} | {'Bankrupt':>8s} | {'LLM Calls':>9s} | {'Tokens (M)':>10s}")
    print("-" * 112)
    for row in summary_rows:
        lbl, n, mc, sc, mp, mb, mcalls, mtok = row
        print(f"{lbl:42s} | {n:2d} | {mc:7.1f} ± {sc:5.1f} | {mp:9.1f} | {mb:8.1f} | {mcalls:9.0f} | {mtok:10.2f}")


if __name__ == "__main__":
    main()
