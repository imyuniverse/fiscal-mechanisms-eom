#!/usr/bin/env python3
"""Generate publication-grade figures (PDF + PNG) for the EoM Fiscal Mechanisms preprint."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 7.8,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

SEED_COST = 1035.0
OUT_DIR = Path("outputs/dirB")
FIG_DIR = Path("paper/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

GROUPS = [
    ("B0_no_evo", "B0: Fixed Roster, No Evo", "#666666", "--", "o"),
    ("B1_vanilla_eom", "B1: Vanilla EoM", "#1f77b4", "-", "s"),
    ("B2_static_high_rent", "B2: Static High Rent (4x)", "#e66101", "-.", "^"),
    ("B3a_tax_only", "B3a: Anti-Cycle Tax Only", "#7b3294", ":", "v"),
    ("B3b_adaptive_rent_only", "B3b: Adaptive Rent Only", "#008837", "--", "D"),
    ("B3_tax_adaptive_rent", "B3: Tax + Adaptive Rent (Ours)", "#d7191c", "-", "*"),
]


def load_group(prefix: str):
    runs = []
    for seed in (1, 2, 3):
        p = OUT_DIR / f"{prefix}_seed{seed}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        eps = d.get("episodes") or []
        best_cost, pop, calls, bk_cum, tax_cum = [], [], [], [], []
        best_s, bk, tax = 0.0, 0, 0.0
        for e in eps:
            s = max(float(e.get("terminal_score") or 0.0), float(e.get("last_checkpoint_score") or 0.0))
            best_s = max(best_s, s)
            best_cost.append(SEED_COST * (1.0 - best_s))
            pop.append(len(e.get("population_snapshot") or []))
            u = e.get("llm_usage_cumulative") or {}
            calls.append(int(u.get("calls") or 0))
            bk += int(e.get("bankruptcies") or 0)
            bk_cum.append(bk)
            tax += float(e.get("cycle_tax_burned") or 0.0)
            tax_cum.append(tax)
        runs.append({
            "seed": seed,
            "best_cost": np.array(best_cost, dtype=float),
            "pop": np.array(pop, dtype=float),
            "calls": np.array(calls, dtype=float),
            "bk": np.array(bk_cum, dtype=float),
            "tax": np.array(tax_cum, dtype=float),
        })
    return runs


def pad_stack(arrs, target_len=20):
    padded = [np.pad(a[:target_len], (0, max(0, target_len - len(a))), mode="edge") for a in arrs]
    return np.vstack(padded)


def make_fig1(all_data):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9), dpi=300)
    xs = np.arange(1, 21)

    for prefix, label, color, ls, _ in GROUPS:
        runs = all_data[prefix]
        c_mat = pad_stack([r["best_cost"] for r in runs], 20)
        p_mat = pad_stack([r["pop"] for r in runs], 20)
        calls_mat = pad_stack([r["calls"] for r in runs], 20)

        mc, sc = c_mat.mean(0), c_mat.std(0)
        mp, sp = p_mat.mean(0), p_mat.std(0)
        mcalls = calls_mat.mean(0)

        lw = 2.2 if prefix in ("B1_vanilla_eom", "B2_static_high_rent", "B3_tax_adaptive_rent") else 1.5
        axes[0].plot(xs, mc, label=label, color=color, linestyle=ls, lw=lw)
        axes[0].fill_between(xs, mc - sc, mc + sc, color=color, alpha=0.10)

        axes[1].plot(xs, mp, label=label, color=color, linestyle=ls, lw=lw)
        axes[1].fill_between(xs, mp - sp, mp + sp, color=color, alpha=0.10)

        axes[2].plot(mcalls, mc, label=label, color=color, linestyle=ls, lw=lw)

    axes[0].axhline(673, color="black", linestyle=":", lw=1.1, label="Prior EoM (GPT-5-mini, $673)")
    axes[0].axhline(930, color="#b2182b", linestyle=":", lw=1.0, alpha=0.7, label="Prior OpenEvolve (GPT-5-mini, $930)")
    axes[0].set_title("(a) Running-Best Cost vs. Episode")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Running-Best Cost ($ ↓)")
    axes[0].set_xlim(1, 20)
    axes[0].set_ylim(540, 1210)
    axes[0].grid(alpha=0.25)

    axes[1].set_title("(b) Active Population Size")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Living Agents")
    axes[1].set_xlim(1, 20)
    axes[1].set_ylim(5, 17)
    axes[1].grid(alpha=0.25)

    axes[2].axhline(673, color="black", linestyle=":", lw=1.1)
    axes[2].set_title("(c) Cost vs. Cumulative LLM Calls")
    axes[2].set_xlabel("Cumulative LLM API Calls")
    axes[2].set_ylabel("Running-Best Cost ($ ↓)")
    axes[2].set_ylim(590, 1080)
    axes[2].grid(alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=[0, 0.08, 1, 1])

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_main_ablation.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig2(all_data):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.9), dpi=300)

    short_labels = ["B0\nFixed\nNo Evo", "B1\nVanilla\nEoM", "B2\nHigh\nRent", "B3a\nTax\nOnly", "B3b\nAdp.\nRent", "B3\nTax+\nAdp."]
    x_pos = np.arange(len(GROUPS))

    # Panel (a): Per-seed final cost + mean bar
    means, stds, colors = [], [], []
    for idx, (prefix, _, color, _, marker) in enumerate(GROUPS):
        runs = all_data[prefix]
        vals = [r["best_cost"][-1] for r in runs]
        means.append(np.mean(vals))
        stds.append(np.std(vals))
        colors.append(color)
        jitter = np.linspace(-0.15, 0.15, len(vals))
        axes[0].scatter(idx + jitter, vals, color=color, edgecolor="black", s=48, zorder=5)

    axes[0].bar(x_pos, means, width=0.52, color=colors, alpha=0.28, edgecolor="black", lw=0.8)
    axes[0].axhline(673, color="black", linestyle=":", lw=1.1, label="Prior EoM (GPT-5-mini, $673)")
    axes[0].axhline(1035, color="gray", linestyle="--", lw=0.9, alpha=0.6, label="Seed Dijkstra ($1035)")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(short_labels)
    axes[0].set_ylabel("Final Running-Best Cost ($ ↓)")
    axes[0].set_ylim(560, 1085)
    axes[0].set_title("(a) Per-Seed Final Cost Distribution (n=3)")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(loc="lower left", frameon=True, framealpha=0.85)

    # Panel (b): Episode-5 Cost vs Total API Calls annotated with mean bankruptcies
    offsets = {
        "B0_no_evo": (10, -4, False),
        "B3a_tax_only": (-92, -16, True),
        "B1_vanilla_eom": (-30, -34, True),
        "B3b_adaptive_rent_only": (14, 14, True),
        "B2_static_high_rent": (12, -4, False),
        "B3_tax_adaptive_rent": (12, -4, False),
    }
    for prefix, label, color, _, marker in GROUPS:
        runs = all_data[prefix]
        ep5_c = np.mean([r["best_cost"][min(4, len(r["best_cost"]) - 1)] for r in runs])
        mean_calls = np.mean([r["calls"][-1] for r in runs])
        mean_bk = np.mean([r["bk"][-1] for r in runs])
        axes[1].scatter(mean_calls, ep5_c, color=color, marker=marker, s=110, edgecolor="black", zorder=5, label=label)
        dx, dy, use_arrow = offsets[prefix]
        ann_kwargs = dict(
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8,
            va="center",
        )
        if use_arrow:
            ann_kwargs["arrowprops"] = dict(arrowstyle="-", color="#666666", lw=0.7, shrinkA=0, shrinkB=5)
        axes[1].annotate(
            f"{prefix.split('_')[0]} (bk={mean_bk:.1f})",
            (mean_calls, ep5_c),
            **ann_kwargs,
        )

    axes[1].set_title("(b) Early Convergence (Ep. 5 Cost) vs. Total API Calls")
    axes[1].set_xlabel("Total LLM API Calls (20 Episodes)")
    axes[1].set_ylabel("Mean Running-Best Cost at Episode 5 ($ ↓)")
    axes[1].set_xlim(2150, 4480)
    axes[1].set_ylim(630, 1110)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_mechanism_analysis.{ext}", bbox_inches="tight")
    plt.close(fig)


def main():
    all_data = {prefix: load_group(prefix) for prefix, *_ in GROUPS}
    make_fig1(all_data)
    make_fig2(all_data)
    print("Generated paper figures in:", FIG_DIR.resolve())


if __name__ == "__main__":
    main()
