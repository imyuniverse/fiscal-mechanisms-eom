#!/usr/bin/env python3
"""Generate publication-grade figures (PDF + PNG) for the EoM Fiscal Mechanisms preprint."""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from audit_dirb import EPISODES, OUT_DIR, ROOT, SEEDS, end_costs, load_run

mpl.rcParams.update({
    "font.family": "serif",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

FIG_DIR = ROOT / "paper" / "figures"

GROUPS = [
    ("B0_no_evo", "B0: Six-Agent Control", "#666666", "--", "o"),
    ("B1_vanilla_eom", "B1: Vanilla EoM", "#1f77b4", "-", "s"),
    ("B2_static_high_rent", "B2: Static High Rent (4x)", "#e66101", "-.", "^"),
    ("B3a_tax_only", "B3a: Anti-Cycle Tax Only", "#7b3294", ":", "v"),
    ("B3b_adaptive_rent_only", "B3b: Adaptive Rent Only", "#008837", "--", "D"),
    ("B3_tax_adaptive_rent", "B3: Tax + Adaptive Rent", "#d7191c", "-", "*"),
]

PRIMARY_BAND_GROUPS = {"B1_vanilla_eom", "B2_static_high_rent", "B3_tax_adaptive_rent"}


def load_group(prefix: str):
    runs = []
    for seed in SEEDS:
        run = load_run(OUT_DIR / f"{prefix}_seed{seed}.json")
        eps = run["episodes"]
        pop, tokens, bk_cum = [], [], []
        bk = 0
        for e in eps:
            pop.append(len(e["population_snapshot"]))
            tokens.append(e["llm_usage_cumulative"]["total_tokens"] / 1e6)
            bk += e["bankruptcies"]
            bk_cum.append(bk)
        runs.append({
            "best_cost": np.array(end_costs([e["terminal_score"] for e in eps])),
            "pop": np.array(pop, dtype=float),
            "tokens_m": np.array(tokens, dtype=float),
            "bk": np.array(bk_cum, dtype=float),
        })
    return runs


def make_fig1(all_data):
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.8), dpi=300)
    xs = np.arange(1, EPISODES + 1)

    for prefix, label, color, ls, _ in GROUPS:
        runs = all_data[prefix]
        c_mat = np.stack([r["best_cost"] for r in runs])
        p_mat = np.stack([r["pop"] for r in runs])
        tok_mat = np.stack([r["tokens_m"] for r in runs])

        med_c, min_c, max_c = np.median(c_mat, 0), c_mat.min(0), c_mat.max(0)
        mean_c = c_mat.mean(0)
        mean_p, min_p, max_p = p_mat.mean(0), p_mat.min(0), p_mat.max(0)
        mean_tok = tok_mat.mean(0)

        is_primary = prefix in PRIMARY_BAND_GROUPS
        lw = 2.2 if is_primary else 1.5
        alpha_line = 1.0 if is_primary else 0.85

        # Panel (a): Median running-best cost with [min, max] range for primary trio (never exceeds $1035 ceiling)
        axes[0].plot(xs, med_c, label=label, color=color, linestyle=ls, lw=lw, alpha=alpha_line)
        if is_primary:
            axes[0].fill_between(xs, min_c, max_c, color=color, alpha=0.13)

        # Panel (b): Mean active population with [min, max] range for primary trio
        axes[1].plot(xs, mean_p, label=label, color=color, linestyle=ls, lw=lw, alpha=alpha_line)
        if is_primary:
            axes[1].fill_between(xs, min_p, max_p, color=color, alpha=0.13)

        # Panel (c): Mean running-best cost vs mean cumulative tokens (M) at each episode
        axes[2].plot(mean_tok, mean_c, label=label, color=color, linestyle=ls, lw=lw, alpha=alpha_line)

    axes[0].axhline(673, color="black", linestyle=":", lw=1.1, label="Prior EoM (GPT-5-mini, $673)")
    axes[0].axhline(930, color="#b2182b", linestyle=":", lw=1.0, alpha=0.7, label="Prior OpenEvolve (GPT-5-mini, $930)")
    axes[0].set_title("(a) Median Best Episode-End Cost")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Best Episode-End Cost ($)")
    axes[0].set_xlim(1, 20)
    axes[0].set_xticks([1, 5, 10, 15, 20])
    axes[0].set_ylim(590, 1065)
    axes[0].grid(alpha=0.25)

    axes[1].set_title("(b) Living Population at Episode End")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Living Agents")
    axes[1].set_xlim(1, 20)
    axes[1].set_xticks([1, 5, 10, 15, 20])
    axes[1].set_ylim(5, 17)
    axes[1].grid(alpha=0.25)

    axes[2].axhline(673, color="black", linestyle=":", lw=1.1)
    axes[2].set_title("(c) Mean Cost vs. Cumulative Tokens")
    axes[2].set_xlabel("Mean Cumulative Tokens (Millions)")
    axes[2].set_ylabel("Mean Best Episode-End Cost ($)")
    axes[2].set_ylim(590, 1065)
    axes[2].grid(alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=[0, 0.08, 1, 1])

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_main_ablation.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig2(all_data):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), dpi=300)

    short_labels = ["B0\nSix-Agent\nControl", "B1\nVanilla\nEoM", "B2\nHigh\nRent", "B3a\nTax\nOnly", "B3b\nAdp.\nRent", "B3\nTax+\nAdp."]
    x_pos = np.arange(len(GROUPS))

    # Panel (a): Strip/dot plot + mean horizontal bar (no truncated-baseline bars)
    for idx, (prefix, _, color, _, _) in enumerate(GROUPS):
        runs = all_data[prefix]
        vals = [r["best_cost"][-1] for r in runs]
        mean_v = float(np.mean(vals))
        med_v = float(np.median(vals))
        jitter = np.linspace(-0.14, 0.14, len(vals))
        axes[0].scatter(idx + jitter, vals, color=color, edgecolor="black", s=54, zorder=5)
        axes[0].hlines(mean_v, idx - 0.24, idx + 0.24, colors=color, lw=2.4, zorder=4)
        axes[0].hlines(med_v, idx - 0.16, idx + 0.16, colors="black", linestyles="--", lw=1.2, zorder=6)

    # Legend entries for mean/median markers & references
    axes[0].axhline(673, color="black", linestyle=":", lw=1.1, label="Prior EoM ($673)")
    axes[0].axhline(1035, color="gray", linestyle="--", lw=0.9, alpha=0.6, label="Seed Dijkstra ($1035)")
    axes[0].plot([], [], color="#444444", lw=2.4, label="Group Mean")
    axes[0].plot([], [], color="black", ls="--", lw=1.2, label="Median")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(short_labels)
    axes[0].set_ylabel("Best Episode-End Cost at Ep. 20 ($)")
    axes[0].set_xlim(-0.55, len(GROUPS) - 0.45)
    axes[0].set_ylim(585, 1070)
    axes[0].set_title("(a) Per-Seed Final Cost Distribution (n=3)", pad=22)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=4, frameon=False, fontsize=8.3, columnspacing=0.9)

    # Panel (b): Final Cost vs Total Tokens per Run (time-aligned: both measured at Episode 20)
    offsets = {
        "B0_no_evo": (10, 4, False),
        "B1_vanilla_eom": (10, -4, False),
        "B3a_tax_only": (10, -4, False),
        "B2_static_high_rent": (-92, 28, True),
        "B3b_adaptive_rent_only": (-82, 18, True),
        "B3_tax_adaptive_rent": (-88, -22, True),
    }
    for prefix, label, color, _, marker in GROUPS:
        runs = all_data[prefix]
        final_c = np.mean([r["best_cost"][-1] for r in runs])
        mean_tok = np.mean([r["tokens_m"][-1] for r in runs])
        mean_bk = np.mean([r["bk"][-1] for r in runs])
        axes[1].scatter(mean_tok, final_c, color=color, marker=marker, s=110, edgecolor="black", zorder=5, label=label)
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
            (mean_tok, final_c),
            **ann_kwargs,
        )

    axes[1].axhline(673, color="black", linestyle=":", lw=1.0, alpha=0.8)
    axes[1].set_title("(b) Final Cost vs. Mean Total Tokens (20 Episodes)", pad=22)
    axes[1].set_xlabel("Mean Total Tokens per Run (Millions)")
    axes[1].set_ylabel("Mean Best Episode-End Cost ($)")
    axes[1].set_xlim(13, 45)
    axes[1].set_ylim(600, 1070)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_mechanism_analysis.{ext}", bbox_inches="tight")
    plt.close(fig)


def main():
    all_data = {prefix: load_group(prefix) for prefix, *_ in GROUPS}
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1(all_data)
    make_fig2(all_data)
    print("Generated paper figures in:", FIG_DIR.resolve())


if __name__ == "__main__":
    main()
