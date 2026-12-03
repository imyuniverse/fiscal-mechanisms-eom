#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   export LOCALHOST_API_KEY="sk-你的DeepSeek密钥"
#   # Optional if using a custom DeepSeek harness gateway:
#   # export LOCALHOST_BASE_URL="https://your-gateway/v1"
#   bash scripts/run_dirB_ablation.sh [NUM_SEEDS=3] [PARALLEL_JOBS=2]

NUM_SEEDS="${1:-3}"
PARALLEL_JOBS="${2:-2}"
export PATH="$(pwd)/.venv/bin:$PATH"
PYTHON_BIN="${PYTHON_BIN:-$(pwd)/.venv/bin/python}"

if [ -z "${LOCALHOST_API_KEY:-}" ]; then
  echo "ERROR: Please run: export LOCALHOST_API_KEY=\"sk-...\"" >&2
  exit 1
fi

mkdir -p outputs/dirB/tmp_configs outputs/dirB/logs

EXP_GROUPS=(
  "B0_no_evo:global_configs/dirB_B0_no_evo.json"
  "B1_vanilla_eom:global_configs/dirB_B1_vanilla_eom.json"
  "B2_static_high_rent:global_configs/dirB_B2_static_high_rent.json"
  "B3a_tax_only:global_configs/dirB_B3a_tax_only.json"
  "B3b_adaptive_rent_only:global_configs/dirB_B3b_adaptive_rent_only.json"
  "B3_tax_adaptive_rent:global_configs/dirB_B3_tax_adaptive_rent.json"
)

run_one() {
  local group="$1"
  local base_cfg="$2"
  local seed="$3"
  local out_json="outputs/dirB/${group}_seed${seed}.json"
  local tmp_cfg="outputs/dirB/tmp_configs/${group}_seed${seed}.json"
  local log_file="outputs/dirB/logs/${group}_seed${seed}.log"

  if [ -f "$out_json" ] && grep -q '"population_final"' "$out_json"; then
    echo "[SKIP] Already completed: $out_json"
    return 0
  fi

  "$PYTHON_BIN" - "$base_cfg" "$tmp_cfg" "$group" "$seed" "$out_json" <<'PY'
import json, os, sys
from pathlib import Path

base_cfg, tmp_cfg, group, seed, out_json = sys.argv[1:]
cfg = json.loads(Path(base_cfg).read_text(encoding="utf-8"))
cfg["profile"] = f"dirB_{group}_seed{seed}"
cfg["run"]["output"] = out_json
if os.environ.get("LOCALHOST_BASE_URL"):
    cfg["model"]["api_base"] = os.environ["LOCALHOST_BASE_URL"]
Path(tmp_cfg).write_text(json.dumps(cfg, indent=2), encoding="utf-8")
PY

  echo "[START] ${group} seed=${seed} -> ${out_json}"
  PYTHONHASHSEED="$seed" "$PYTHON_BIN" main.py "$tmp_cfg" >"$log_file" 2>&1
  echo "[DONE]  ${group} seed=${seed}"
}

for item in "${EXP_GROUPS[@]}"; do
  group="${item%%:*}"
  base_cfg="${item#*:}"
  for seed in $(seq 1 "$NUM_SEEDS"); do
    while [ "$(jobs -rp | wc -l | tr -d ' ')" -ge "$PARALLEL_JOBS" ]; do
      sleep 5
    done
    run_one "$group" "$base_cfg" "$seed" &
  done
done
wait

echo "All Direction B ablation runs completed! Generating figures..."
"$PYTHON_BIN" scripts/plot_dirB_results.py
