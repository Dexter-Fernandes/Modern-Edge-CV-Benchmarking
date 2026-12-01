#!/usr/bin/env bash
# R2: laptop CPU timing for every config, timing only (accuracy comes from the pod).
#
# Policy (docs/agent-tasks.md, "Speed policy"): --skip-accuracy, --device cpu, --repeats 3, sync plus async at
# concurrency 4 (the laptop has 4 threads). Fast models use 20 warmup / 200 measured iterations. Models that take
# over about a second per request use 5 warmup / 50 measured and their output directories end in "-reduced", so a
# reduced row is never mistaken for a full-policy row.
#
# Resumable: each (config, model, mode) writes a marker in $STATE and is skipped on re-run (FORCE=1 redoes all).
# Run it with nothing else heavy on the laptop, on AC power, and read the temperature columns in the results.
#   bash scripts/laptop_cpu_timing.sh            # everything
#   bash scripts/laptop_cpu_timing.sh detection_v1 depth_v1   # a subset of configs
set -Eeuo pipefail

REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
PY=${PY:-$REPO/.venv/bin/python}
DATA=${DATA:-$REPO/data}
MODELS=${MODELS:-$REPO/models}
OUT=${OUT:-$REPO/outputs}
STATE=${STATE:-$REPO/.tmp/r2_state}
LOCK=${LOCK:-$REPO/.tmp/heavy.lock}
TIMING_IMAGES=${TIMING_IMAGES:-100}
FAST_MODELS=" yolov8n yolov10n yolo26n "          # full policy; everything else is "heavy" and reduced
CONFIGS=("$@"); [[ ${#CONFIGS[@]} -gt 0 ]] || CONFIGS=(detection_v1 open_vocab_v1 segmentation_v1 depth_v1)

mkdir -p "$STATE" "$REPO/.tmp/matplotlib" "$OUT"
export PYTHONPATH=$REPO/src MPLCONFIGDIR=$REPO/.tmp/matplotlib TMPDIR=$REPO/.tmp
cd "$REPO"

edge() { flock "$LOCK" "$PY" -m edgecvbench "$@"; }
has_async() { "$PY" "$REPO/scripts/pod_helpers.py" has-async "configs/$1.yaml"; }

run_one() {  # cfg model label modeargs...
  local cfg=$1 model=$2 label=$3; shift 3
  local reduced="" warm=20 meas=200 name marker
  if [[ $FAST_MODELS != *" $model "* ]]; then reduced="-reduced"; warm=5; meas=50; fi
  name=laptop-$cfg-time-cpu-$model-$label$reduced
  marker=$STATE/$name.done
  if [[ -f $marker && -z ${FORCE:-} ]]; then echo "[skip] $name"; return 0; fi
  echo "=== $(date -u +%FT%TZ) $name (warmup $warm, measured $meas, repeats 3)"
  if edge benchmark-suite --config "configs/$cfg.yaml" --data-dir "$DATA" --models-dir "$MODELS" \
       --outputs-root "$OUT/laptop-runs" --output-dir "$OUT/$name" --model "$model" --device cpu \
       --skip-accuracy --repeats 3 --warmup-iterations "$warm" --measurement-iterations "$meas" \
       --max-images "$TIMING_IMAGES" --progress plain "$@"; then
    touch "$marker"
  else
    echo "SOFT-FAIL $name" | tee -a "$STATE/soft_failures.txt"
  fi
}

list_models() { "$PY" "$REPO/scripts/pod_helpers.py" models "configs/$1.yaml"; }

# Fast models first, then the heavy ones, so partial results are useful early.
for pass in fast heavy; do
  for cfg in "${CONFIGS[@]}"; do
    for model in $(list_models "$cfg"); do
      if [[ $FAST_MODELS == *" $model "* ]]; then [[ $pass == fast ]] || continue; else [[ $pass == heavy ]] || continue; fi
      run_one "$cfg" "$model" sync --mode sync
      if has_async "$cfg"; then run_one "$cfg" "$model" async4 --mode async --concurrency 4; fi
    done
  done
done
echo "=== R2 finished $(date -u +%FT%TZ). Soft failures: $(cat "$STATE/soft_failures.txt" 2>/dev/null | wc -l)"
