# Fiscal Mechanisms in Evolving Language-Agent Economies

Code, configurations, figures, and arXiv preprint LaTeX source for:

> **Fiscal Mechanisms in Evolving Language-Agent Economies: Disentangling Workspace Persistence, Anti-Cycle Taxation, and Adaptive Rent**

Built on top of the official MIT-licensed [zhentingqi/EoM](https://github.com/zhentingqi/EoM) codebase (*Economy of Minds*, NeurIPS 2026, [arXiv:2606.02859](https://arxiv.org/abs/2606.02859)).

## Key Additions
- **Anti-Cycle Transfer Tax & Stagnation-Adaptive Rent** in `hayekmas/base/config.py` and `hayekmas/base/mas.py` (all disabled by default at `0.0` for 100% backward compatibility with vanilla EoM).
- **Thread-Safe API Call & Token Telemetry** in `hayekmas/utils/llm.py` and `hayekmas/adapters/cloudcast/runtime.py`, logging per-episode/cumulative calls, tokens, cycle-tax burned, stagnation streak, and effective rent.
- **Controlled $6 \times 3$ CloudCast Ablation Suite**:
  - `global_configs/dirB_B0_no_evo.json` (No Evolution, Persistent Workspace)
  - `global_configs/dirB_B1_vanilla_eom.json` (Vanilla EoM)
  - `global_configs/dirB_B2_static_high_rent.json` (Static $4\times$ Rent)
  - `global_configs/dirB_B3a_tax_only.json` (Anti-Cycle Tax Only)
  - `global_configs/dirB_B3b_adaptive_rent_only.json` (Stagnation-Adaptive Rent Only)
  - `global_configs/dirB_B3_tax_adaptive_rent.json` (Combined Tax + Adaptive Rent)
- **Paper & Figures**: `paper/main.tex`, `paper/references.bib`, `paper/figures/`, and ready-to-upload `paper/arxiv_submission.tar.gz`.

## Reproducing the $6 \times 3$ Study

```bash
export LOCALHOST_API_KEY="sk-your-deepseek-key"
# Optional if using an OpenAI-compatible gateway:
# export LOCALHOST_BASE_URL="https://api.deepseek.com/v1"

bash scripts/run_dirB_ablation.sh 3 2
.venv/bin/python scripts/generate_paper_figures.py
```

## Main Results (`deepseek-chat`, 20 Episodes, $n=3$ Seeds)

| Configuration | Final Cost (\$ ↓) | Ep. 5 Cost (\$ ↓) | Breakthroughs (<\$930) | Final Pop. | Bankruptcies | LLM Calls |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0: No Evolution (Persistent WS)** | 786.9 ± 175.6 | 955.0 | 2/3 | **6.0** | 0.7 | **2,357** |
| **B1: Vanilla EoM** | 1029.9 ± 7.2 | 1029.9 | 0/3 | 13.0 | 1.3 | 3,659 |
| **B2: Static High Rent (4×)** | **679.4 ± 61.8** | 930.0 | **3/3** | 14.0 | 9.0 | 3,717 |
| **B3a: Anti-Cycle Tax Only** | 904.5 ± 105.9 | 1031.1 | 2/3 | 12.3 | 2.0 | 3,499 |
| **B3b: Adaptive Rent Only** | 754.9 ± 183.0 | 1035.0 | 2/3 | 12.3 | 3.3 | 3,775 |
| **B3: Tax + Adaptive Rent (Ours)** | **668.8 ± 61.7** | **674.0** | **3/3** | 12.0 | 0.0 | 3,691 |

## Experimental Logs & Large Run Artifacts
The 18 raw CloudCast run JSON files (`outputs/dirB/*.json`, ~6-7 MB each) and 18 execution logs (`logs/*.log`) are intentionally excluded from this Git repository due to file size and are preserved locally as experimental evidence. They will be shared separately (e.g., as GitHub Release assets or compact summaries).
