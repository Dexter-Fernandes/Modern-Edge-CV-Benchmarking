#!/usr/bin/env bash
# One-shot RunPod session for the benchmark. Run in the pod terminal from a fresh clone:
#
#   git clone <repo-url> && cd <repo> && bash scripts/runpod_run.sh
#
# Stages (each writes a marker in $STATE and is skipped on re-run; FORCE=1 redoes all, or delete one marker):
#   install  data  models  smoke  cost  full  package
# Run a subset with: bash scripts/runpod_run.sh smoke cost
# It relaunches itself inside tmux (session "edgecv") and logs to $LOG. Only the 'models' and 'cost'
# stages wait for you. Everything else runs unattended; per-row failures are recorded, not fatal.
set -Eeuo pipefail

REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
DATA=${DATA:-$REPO/data}
MODELS=${MODELS:-$REPO/models}
OUT=${OUT:-$REPO/outputs}
STATE=${STATE:-$REPO/.pod_state}
LOG=${LOG:-$STATE/run.log}
PY=${PY:-python3}
PROBE_IMAGES=${PROBE_IMAGES:-100}       # images per cost-check probe
TIMING_IMAGES=${TIMING_IMAGES:-100}     # images loaded for the GPU timing passes
WORKSPACE_GB=${WORKSPACE_GB:-6}         # TensorRT builder workspace
ORT_GPU_PIN=${ORT_GPU_PIN:-onnxruntime-gpu>=1.19,<1.27}  # CUDA 12 wheels; 1.27+ targets CUDA 13
EXTRAS=${EXTRAS:-gpu,vision,tensorrt,export,sam,depth,gdino,int8}
# `esam` is left out on purpose: it only serves the laptop-side EfficientViT-SAM export and pulls the
# CPU `onnxruntime` wheel, which breaks `onnxruntime-gpu`. The E-model ONNX files arrive from the laptop.

CONFIGS=(detection_v1 segmentation_v1 depth_v1 open_vocab_v1)
declare -A HEAVY_MODEL=([detection_v1]=rtdetr-l [segmentation_v1]=efficientvit-sam-l0
                        [depth_v1]=depth-anything-v2-small [open_vocab_v1]=grounding-dino-tiny)
E_TARBALL=$REPO/models-e.tar
E_DIRS=(mobilesam efficientvit-sam-l0 depth-anything-v2-small grounding-dino-tiny)

# --- relaunch in tmux, log everything -------------------------------------------------------------
mkdir -p "$STATE" "$OUT" "$REPO/.tmp/matplotlib"
if [[ -z ${TMUX:-} && -z ${POD_NO_TMUX:-} ]]; then
  if command -v tmux >/dev/null 2>&1; then
    printf -v cmd '%q ' bash "$0" "$@"
    echo "Relaunching inside tmux session 'edgecv' (detach: Ctrl-b d, reattach: tmux attach -t edgecv)."
    exec tmux new-session -A -s edgecv "$cmd"
  fi
  echo "tmux not found; continuing without it (a dropped connection will kill the run, so re-run to resume)."
fi
exec > >(tee -a "$LOG") 2>&1
cd "$REPO"
export TMPDIR=$REPO/.tmp MPLCONFIGDIR=$REPO/.tmp/matplotlib PIP_DISABLE_PIP_VERSION_CHECK=1

# --- helpers --------------------------------------------------------------------------------------
die() { echo "FATAL: $*" >&2; exit 1; }
edge() { "$PY" -m edgecvbench "$@"; }
helper() { "$PY" "$REPO/scripts/pod_helpers.py" "$@"; }
soft() { "$@" || { echo "SOFT-FAIL ($?): $*" | tee -a "$STATE/soft_failures.txt"; }; }
trap 'echo "Stopped at line $LINENO. Re-run the same command to resume; finished stages are skipped." >&2' ERR

run_stage() {
  local name=$1; shift
  if [[ -f $STATE/$name.done && -z ${FORCE:-} ]]; then echo "[skip] $name (done)"; return 0; fi
  echo "=== STAGE $name start $(date -u +%FT%TZ)"
  "$@"
  touch "$STATE/$name.done"
  echo "=== STAGE $name done $(date -u +%FT%TZ)"
}

check_env() { helper check-env; }

fix_ort() {
  # Two ONNX Runtime wheels in one env break each other: keep only onnxruntime-gpu.
  if "$PY" -m pip show onnxruntime >/dev/null 2>&1; then
    echo "CPU onnxruntime found next to onnxruntime-gpu; reinstalling onnxruntime-gpu only."
    "$PY" -m pip uninstall -y onnxruntime onnxruntime-gpu
    "$PY" -m pip install "$ORT_GPU_PIN"
  fi
}

# --- stage 1: install -----------------------------------------------------------------------------
stage_install() {
  command -v nvidia-smi >/dev/null || die "nvidia-smi not found: this is not a GPU pod."
  nvidia-smi
  # Keep the pod image's CUDA torch: constrain it so a dependency cannot swap in another build.
  "$PY" - <<'PY' > "$STATE/constraints.txt"
from importlib import metadata
for name in ("torch", "torchvision", "torchaudio"):
    try:
        print(f"{name}=={metadata.version(name)}")
    except metadata.PackageNotFoundError:
        pass
PY
  echo "Constraints:"; cat "$STATE/constraints.txt"
  "$PY" -m pip install -c "$STATE/constraints.txt" -e ".[$EXTRAS]" openvino
  fix_ort
  if ! check_env; then
    echo "Environment check failed; reinstalling onnxruntime-gpu pinned to '$ORT_GPU_PIN' (CUDA 12 build)."
    "$PY" -m pip install --force-reinstall --no-deps "$ORT_GPU_PIN"
    check_env || die "ONNX Runtime CUDA or TensorRT is still unusable. See PROBLEM lines above."
  fi
}

# --- stage 2: data --------------------------------------------------------------------------------
stage_data() {
  edge prepare-data --dataset coco2017 --data-dir "$DATA" --download --strict
  edge prepare-data --dataset nyuv2 --data-dir "$DATA" --download --strict
}

# --- stage 3: models ------------------------------------------------------------------------------
wait_for_e_models() {
  if [[ -d $MODELS/artifacts/mobilesam && -f $MODELS/artifacts/grounding-dino-tiny/prompt.json && ! -f $E_TARBALL ]]; then
    echo "E-model artifacts already present, not waiting for a tarball."; return 0
  fi
  command -v runpodctl >/dev/null 2>&1 || die "runpodctl is not installed in this image. Install it (https://docs.runpod.io/runpodctl/overview) or copy models-e.tar to $E_TARBALL by any other means, then re-run."
  cat <<EOF

=== The E-model ONNX files must come from the laptop ===
On the LAPTOP, from the repository root (this tar excludes IRs and engines, which are rebuilt here):

  tar -C models --exclude=openvino --exclude='*.engine' -cf models-e.tar \\
      $(printf 'artifacts/%s ' "${E_DIRS[@]}")
  runpodctl send models-e.tar

runpodctl prints a one-time code. Paste it below (or run 'runpodctl receive <code>' in $REPO yourself;
this script also notices $E_TARBALL appearing).
EOF
  until [[ -f $E_TARBALL ]]; do
    local code=""
    read -r -t 20 -p "receive code (blank = keep waiting): " code || true
    echo
    if [[ -n $code ]]; then (cd "$REPO" && soft runpodctl receive "${code##* }"); fi
  done
  tar -C "$MODELS" -xf "$E_TARBALL"
}

stage_models() {
  echo "--- Ultralytics exports (detection_v1 models)"
  local m fmt
  # Order matters: openvino_int8 quantizes the openvino IR. One call per format so a failure only costs that cell.
  for m in $(helper models configs/detection_v1.yaml); do
    for fmt in onnx openvino openvino_int8 tensorrt tensorrt_fp16 tensorrt_int8; do
      soft edge prepare-models --config configs/detection_v1.yaml --models-dir "$MODELS" \
        --model "$m" --download --export "$fmt"
    done
  done
  fix_ort   # Ultralytics may auto-install the CPU onnxruntime
  check_env || die "Environment broke during the exports (see PROBLEM lines)."

  echo "--- E-model ONNX files from the laptop"
  wait_for_e_models

  echo "--- OpenVINO IRs (Grounding DINO and Depth Anything; the SAM models read ONNX directly)"
  soft "$PY" scripts/export/openvino_ir.py --onnx "$MODELS/artifacts/grounding-dino-tiny/grounding_dino_tiny_800.onnx"
  if [[ ! -f $MODELS/artifacts/depth-anything-v2-small/openvino/model.xml ]]; then
    soft "$PY" scripts/export/depth_anything_openvino.py "$MODELS/artifacts/depth-anything-v2-small"
  fi

  echo "--- TensorRT FP16 engines for the E models (Ultralytics cannot export them)"
  soft edge build-engine --config configs/segmentation_v1.yaml --models-dir "$MODELS" \
    --model mobilesam --model efficientvit-sam-l0 --precision fp16 --workspace-gb "$WORKSPACE_GB"
  soft edge build-engine --config configs/depth_v1.yaml --models-dir "$MODELS" \
    --model depth-anything-v2-small --precision fp16 --workspace-gb "$WORKSPACE_GB"
  soft edge build-engine --config configs/open_vocab_v1.yaml --models-dir "$MODELS" \
    --model grounding-dino-tiny --precision fp16 --workspace-gb "$WORKSPACE_GB"

  "$PY" scripts/count_params.py --models-dir "$MODELS"
}

# --- stage 4: smoke -------------------------------------------------------------------------------
stage_smoke() {
  local cfg
  for cfg in "${CONFIGS[@]}"; do
    echo "--- smoke $cfg (10 images, tiny iteration counts)"
    soft edge benchmark-suite --config "configs/$cfg.yaml" --data-dir "$DATA" --models-dir "$MODELS" \
      --outputs-root "$OUT/pod-smoke-runs" --output-dir "$OUT/pod-smoke-$cfg" \
      --max-images 10 --warmup-iterations 2 --measurement-iterations 5 --progress plain
    [[ -f $OUT/pod-smoke-$cfg/results.json ]] && helper rows "$OUT/pod-smoke-$cfg/results.json" | tee -a "$STATE/smoke_failures.txt"
  done
  echo "Smoke failures are listed above and in $STATE/smoke_failures.txt. They do not stop the run."
}

# --- stage 5: cost check --------------------------------------------------------------------------
stage_cost() {
  local cfg m dev start secs n tsecs total_timing=0
  mkdir -p "$STATE/probes"
  rm -f "$STATE"/probes/*.json
  for cfg in "${CONFIGS[@]}"; do
    for m in $(helper models "configs/$cfg.yaml"); do
      for dev in cpu cuda; do
        start=$(date +%s)
        soft edge benchmark-suite --config "configs/$cfg.yaml" --data-dir "$DATA" --models-dir "$MODELS" \
          --outputs-root "$OUT/pod-probe-runs" --output-dir "$OUT/pod-probe-$cfg-$m-$dev" \
          --model "$m" --device "$dev" --skip-timing --max-images "$PROBE_IMAGES" --progress plain
        secs=$(( $(date +%s) - start ))
        [[ -f $OUT/pod-probe-$cfg-$m-$dev/results.json ]] && helper probe-record --config-id "$cfg" --model "$m" \
          --device "$dev" --seconds "$secs" --images "$PROBE_IMAGES" \
          --results "$OUT/pod-probe-$cfg-$m-$dev/results.json" --out "$STATE/probes/$cfg-$m-$dev.json"
      done
    done
  done
  helper plan "$STATE/probes" --plan-out "$STATE/accuracy_plan.tsv"

  echo "--- GPU timing estimate: one real row per config (heaviest model, ORT CUDA sync, repeats 3), times the row count"
  for cfg in "${CONFIGS[@]}"; do
    edge benchmark-suite --config "configs/$cfg.yaml" --data-dir "$DATA" --models-dir "$MODELS" --device cuda \
      --outputs-root "$OUT/pod-probe-runs" --output-dir "$OUT/pod-probe-$cfg-dry" --dry-run --progress off >/dev/null
    n=$(helper timing-rows "$OUT/pod-probe-$cfg-dry/results.json")
    start=$(date +%s)
    soft edge benchmark-suite --config "configs/$cfg.yaml" --data-dir "$DATA" --models-dir "$MODELS" \
      --outputs-root "$OUT/pod-probe-runs" --output-dir "$OUT/pod-probe-$cfg-timing" --model "${HEAVY_MODEL[$cfg]}" \
      --runtime onnxruntime --device cuda --mode sync --skip-accuracy --repeats 3 \
      --max-images "$TIMING_IMAGES" --progress plain
    tsecs=$(( ($(date +%s) - start) * n ))
    total_timing=$(( total_timing + tsecs ))
    echo "$cfg: $n GPU timing rows x probe $(( tsecs / (n > 0 ? n : 1) )) s = ~$(( tsecs / 60 )) min (rough)"
  done
  echo "GPU timing projection: ~$(( total_timing / 60 )) min. Add it to the accuracy projection above, plus the stage durations already spent."
  echo "Rows marked first-500-ids will be scored on the first 500 image ids only and labelled so in the output directory name."
  local ans=""
  until [[ $ans == continue ]]; do read -r -p "Check the projection against the budget. Type 'continue' to start the full run: " ans; done
}

# --- stage 6: full run ----------------------------------------------------------------------------
suite_acc() {  # cfg model device images label
  local cfg=$1 m=$2 dev=$3 images=$4 label=$5 name
  name=pod-$cfg-acc-$m-$dev
  [[ $label == full ]] || name+="-$label"
  echo "--- accuracy $cfg $m $dev ($images images, $label)"
  soft edge benchmark-suite --config "configs/$cfg.yaml" --data-dir "$DATA" --models-dir "$MODELS" \
    --outputs-root "$OUT/pod-runs" --output-dir "$OUT/$name" --model "$m" --device "$dev" \
    --skip-timing --max-images "$images" --progress plain
  [[ -f $OUT/$name/results.json ]] && helper rows "$OUT/$name/results.json"
  return 0
}

suite_timing() {  # cfg label then extra suite args
  local cfg=$1 label=$2; shift 2
  echo "--- GPU timing $cfg $label"
  soft edge benchmark-suite --config "configs/$cfg.yaml" --data-dir "$DATA" --models-dir "$MODELS" \
    --outputs-root "$OUT/pod-runs" --output-dir "$OUT/pod-$cfg-time-cuda-$label" --device cuda \
    --skip-accuracy --repeats 3 --warmup-iterations 20 --measurement-iterations 200 \
    --max-images "$TIMING_IMAGES" --progress plain "$@"
  [[ -f $OUT/pod-$cfg-time-cuda-$label/results.json ]] && helper rows "$OUT/pod-$cfg-time-cuda-$label/results.json"
  return 0
}

stage_full() {
  [[ -f $STATE/accuracy_plan.tsv ]] || die "No accuracy plan: run the 'cost' stage first."
  local cfg model dev images label name
  while IFS=$'\t' read -r cfg model dev images label; do
    name=pod-$cfg-acc-$model-$dev
    run_stage "full-$name-$label" suite_acc "$cfg" "$model" "$dev" "$images" "$label"
  done < "$STATE/accuracy_plan.tsv"
  for cfg in "${CONFIGS[@]}"; do
    run_stage "full-$cfg-time-sync" suite_timing "$cfg" sync --mode sync
    if helper has-async "configs/$cfg.yaml"; then
      run_stage "full-$cfg-time-async4" suite_timing "$cfg" async4 --mode async --concurrency 4
      run_stage "full-$cfg-time-async8" suite_timing "$cfg" async8 --mode async --concurrency 8
    fi
  done
}

# --- stage 7: package -----------------------------------------------------------------------------
stage_package() {
  local tarball=$REPO/pod-results.tar.gz meta=$OUT/pod-run-meta
  mkdir -p "$meta"
  cp "$LOG" "$meta/run.log"
  cp -f "$STATE"/*.txt "$STATE/probes"/*.json "$meta/" 2>/dev/null || true
  nvidia-smi > "$meta/nvidia-smi.txt" 2>&1 || true
  "$PY" -m pip freeze > "$meta/pip-freeze.txt" 2>&1 || true
  echo "Soft failures recorded during the run:"; cat "$STATE/soft_failures.txt" 2>/dev/null || echo "  none"
  tar -C "$(dirname "$OUT")" -czf "$tarball" "$(basename "$OUT")"
  du -sh "$tarball"
  cat <<EOF

Done. In this pod terminal:   runpodctl send $tarball
Then on the LAPTOP:           runpodctl receive <code>      (and tar -xzf pod-results.tar.gz)
Check that outputs/pod-*/system.json names the GPU, then delete the pod.
EOF
}

# --- main -----------------------------------------------------------------------------------------
[[ ${FORCE:-} == 1 ]] && echo "FORCE=1: every stage reruns."
stages=("$@")
[[ ${#stages[@]} -gt 0 ]] || stages=(install data models smoke cost full package)
for s in "${stages[@]}"; do
  case $s in
    install|data|models|smoke|cost|full|package) run_stage "$s" "stage_$s" ;;
    *) die "unknown stage '$s' (install data models smoke cost full package)" ;;
  esac
done
echo "All requested stages finished. Log: $LOG"
