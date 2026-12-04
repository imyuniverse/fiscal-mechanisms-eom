# Fiscal Mechanisms in Evolving Language-Agent Economies

Code, configurations, figures, and arXiv preprint LaTeX source for:

> **Fiscal Mechanisms in Evolving Language-Agent Economies: A CloudCast Pilot of Cycle Taxation and Adaptive Rent**

Built on top of the official MIT-licensed [zhentingqi/EoM](https://github.com/zhentingqi/EoM) codebase (*Economy of Minds*, NeurIPS 2026, [arXiv:2606.02859](https://arxiv.org/abs/2606.02859)).

## Key Additions
- **Anti-Cycle Transfer Tax & Stagnation-Adaptive Rent** in `hayekmas/base/config.py` and `hayekmas/base/mas.py`. Both mechanisms are opt-in. A positive net credited reward resets the rent streak.
- **Thread-Safe API Call & Token Telemetry** in `hayekmas/utils/llm.py` and `hayekmas/adapters/cloudcast/runtime.py`, logging per-episode/cumulative calls, tokens, cycle-tax burned, stagnation streak, and effective rent.
- **Controlled 6 x 3 CloudCast Ablation Suite**:
  - `global_configs/dirB_B0_no_evo.json` (Fixed Population, No Periodic Births, Zero Rent)
  - `global_configs/dirB_B1_vanilla_eom.json` (Vanilla EoM)
  - `global_configs/dirB_B2_static_high_rent.json` (Static 4x Rent)
  - `global_configs/dirB_B3a_tax_only.json` (Anti-Cycle Tax Only)
  - `global_configs/dirB_B3b_adaptive_rent_only.json` (Stagnation-Adaptive Rent Only)
  - `global_configs/dirB_B3_tax_adaptive_rent.json` (Combined Tax + Adaptive Rent)
- **Paper & Figures**: `paper/main.tex`, `paper/references.bib`, `paper/figures/`, and ready-to-upload `paper/arxiv_submission.tar.gz`.

## Reproducing the 6 x 3 Study

```bash
export LOCALHOST_API_KEY="sk-your-deepseek-key"
# Optional if using an OpenAI-compatible gateway:
# export LOCALHOST_BASE_URL="https://api.deepseek.com/v1"

bash scripts/run_dirB_ablation.sh 3 2
.venv/bin/python scripts/generate_paper_figures.py
```

## Main Results (`deepseek-chat`, 20 Episodes, n=3 Completed Runs, Sample SD ddof=1)

| Configuration | Final Cost ($ ↓) | Ep. 5 Cost ($ ↓) | Breakthroughs (<$930) | Final Pop. | Bankruptcies | LLM Calls | Mean Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0: Six-Agent Control** | 786.9 ± 215.1 | 955.0 ± 138.6 | 2/3 | **6.0** | 0.7 | **2,357** | 20.9M |
| **B1: Vanilla EoM** | 1029.9 ± 8.8 | 1029.9 ± 8.8 | 0/3 | 13.0 | 1.3 | 3,659 | **16.3M** |
| **B2: Static High Rent (4x)** | 679.4 ± 75.7 | 930.0 ± 181.9 | **3/3** | 14.0 | 9.0 | 3,717 | 35.2M |
| **B3a: Anti-Cycle Tax Only** | 904.5 ± 129.7 | 1031.1 ± 6.8 | 2/3 | 12.3 | 2.0 | 3,499 | 19.1M |
| **B3b: Adaptive Rent Only** | 754.9 ± 224.1 | 1035.0 ± 0.0 | 2/3 | 12.3 | 3.3 | 3,775 | 40.2M |
| **B3: Tax + Adaptive Rent** | **668.8 ± 75.6** | **674.0 ± 71.3** | **3/3** | 12.0 | 0.0 | 3,691 | 37.2M |

Costs are the best verified episode-end costs through the stated horizon. B0 preserves six roles and allows forced prompt repair after bankruptcy.

## Experimental Logs & Large Run Artifacts
The 18 raw CloudCast run JSON files (`outputs/dirB/*.json`, ~6-7 MB each) and 24 execution logs (`logs/dirB_*.log`, including 18 completed runs and 6 excluded incomplete attempts) are intentionally excluded from this Git repository due to file size and are preserved locally as experimental evidence. They will be shared separately (e.g., as GitHub Release assets or compact summaries).

When these files are available locally, run `python3 -B scripts/audit_dirb.py` to verify the finalized JSONs against the logs and print the attempt summaries, input hashes, and paper statistics. The audit uses the Python standard library and does not contact a model or write files.
