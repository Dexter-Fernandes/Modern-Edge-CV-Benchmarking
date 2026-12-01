# Project Status

This document tracks the current implementation state for Modern Edge CV Benchmarking. It is intended for project handoff and planning. The public overview remains in [../README.md](../README.md).

## Current Phase

The project is in v1 development. It is not yet a completed benchmark and does not publish final benchmark results.

Current focus:

- run the full publishable COCO val2017 benchmark for `YOLOv10n`
- keep the benchmark Docker-first and reproducible
- run suites safely across machines with different hardware
- record unsupported or unavailable combinations as skipped rows with clear reasons

## Implemented

Current `YOLOv8n` paths:

- ONNX Runtime CPU sync
- ONNX Runtime CPU async
- ONNX Runtime CUDA sync, with graceful CUDA provider availability detection
- ONNX Runtime CUDA async, with threaded async execution matching ONNX Runtime CPU async behavior
- OpenVINO CPU sync
- OpenVINO CPU async via `AsyncInferQueue`
- TensorRT CUDA sync, with graceful TensorRT/CUDA availability detection
- TensorRT CUDA async, using the TensorRT `.engine` artifact path

Current `YOLOv10n` paths:

- ONNX Runtime CPU sync
- ONNX Runtime CPU async
- ONNX Runtime CUDA sync, with graceful CUDA provider availability detection
- ONNX Runtime CUDA async, with threaded async execution matching ONNX Runtime CPU async behavior
- OpenVINO CPU sync
- OpenVINO CPU async via `AsyncInferQueue`
- TensorRT CUDA sync, with graceful TensorRT/CUDA availability detection
- TensorRT CUDA async, using the TensorRT `.engine` artifact path

Current `YOLO26n` paths:

- ONNX Runtime CPU sync
- ONNX Runtime CPU async
- ONNX Runtime CUDA sync, with graceful CUDA provider availability detection
- ONNX Runtime CUDA async, with threaded async execution matching ONNX Runtime CPU async behavior
- OpenVINO CPU sync
- OpenVINO CPU async via `AsyncInferQueue`
- TensorRT CUDA sync, with graceful TensorRT/CUDA availability detection
- TensorRT CUDA async, using the TensorRT `.engine` artifact path

Current `RT-DETR-L` paths:

- ONNX Runtime CPU sync
- ONNX Runtime CPU async
- ONNX Runtime CUDA sync, with graceful CUDA provider availability detection
- ONNX Runtime CUDA async, with threaded async execution matching ONNX Runtime CPU async behavior
- OpenVINO CPU sync
- OpenVINO CPU async via `AsyncInferQueue`
- TensorRT CUDA sync, with graceful TensorRT/CUDA availability detection
- TensorRT CUDA async, using the TensorRT `.engine` artifact path

Implemented benchmark infrastructure:

- Python package and CLI entrypoint
- v1 detection config at `configs/detection_v1.yaml`
- COCO val2017 validation/download support
- model cache validation with opt-in weight download/export
- ONNX, OpenVINO, and TensorRT export support for `YOLOv8n`, `YOLOv10n`, `YOLO26n`, `YOLOv8m`, and `RT-DETR-L`
- model-family routing for YOLO-family, YOLO end-to-end, and transformer-detector postprocessing
- COCO-format prediction output
- COCO AP metrics: `AP`, `AP50`, `AP75`, `APs`, `APm`, `APl`
- latency and throughput reporting
- runtime/library version fields in result rows
- system metadata in `system.json`
- single-run output directories:
  `outputs/[model]-[runtime]-[device]-run-[XXX]`
- suite output directories:
  `outputs/suite-run-[XXX]`
- suite-level command that expands the config matrix
- suite progress modes: `plain`, `json`, `off`, `tqdm`, and `rich`
- Rich suite progress uses a single live dashboard and captures backend stderr warnings so runtime noise does not corrupt the display
- graceful skipped rows for unavailable hardware, missing artifacts, unsupported combinations, and unimplemented paths
- `artifact_size_mb` in result rows (on-disk size of the runtime artifact; OpenVINO sums its directory) and in the Markdown report
- Markdown reports with highlighted best values:
  higher is better for AP and throughput; lower is better for latency; all-equal columns are not highlighted

Current module ownership after cleanup:

- `src/edgecvbench/cli.py` owns argument parsing and command dispatch.
- `src/edgecvbench/reporting.py` owns `results.csv` writing, Markdown report generation, report value formatting, and best-value highlighting.
- `src/edgecvbench/suite.py` owns `benchmark-suite` orchestration, including matrix filtering, suite preflight rows, dry-run/planned rows, failed rows, and suite artifact writing.
- `src/edgecvbench/paths.py` owns output directory naming/allocation for single benchmark runs and suite runs.
- `src/edgecvbench/support.py` owns the implemented benchmark path registry. New runtime/device paths should extend this registry.

## V1 Models

Configured v1 models:

- `YOLOv8n`
- `YOLOv10n`
- `YOLO26n`
- `RT-DETR-L`
- `YOLOv8m` (size-matched CNN peer, task D5)

`YOLOv8n`, `YOLOv10n`, `YOLO26n`, and `RT-DETR-L` have implemented inference paths right now. `YOLO26n` uses YOLO26's default end-to-end detection head and has passed artifact-backed smoke validation. `RT-DETR-L` uses transformer-detector preprocessing and postprocessing, and its full configured runtime matrix has passed artifact-backed smoke validation.

## Runtime Matrix Status

| Runtime | CPU | NVIDIA GPU | Sync | Async |
| --- | --- | --- | --- | --- |
| OpenVINO | Implemented for `YOLOv8n`, `YOLOv10n`, `YOLO26n`, and `RT-DETR-L` | Not v1 target | Implemented for all v1 models | Implemented for all v1 models |
| ONNX Runtime | Implemented for `YOLOv8n`, `YOLOv10n`, `YOLO26n`, and `RT-DETR-L` | Implemented for all v1 models via CUDA Execution Provider | Implemented for all v1 models | Implemented for all v1 models |
| TensorRT | Not applicable | Implemented for all v1 models via TensorRT engine | Implemented for all v1 models | Implemented for all v1 models |
| TensorRT FP16 (`tensorrt_fp16`) | Not applicable | Implemented for all v1 models via a `half=True` TensorRT engine (`<model>-fp16.engine`); unit-tested with fake sessions, not yet run on a GPU | Implemented for all v1 models | Implemented for all v1 models |
| OpenVINO INT8 (`openvino_int8`) | NNCF post-training INT8 of the FP32 IR (`openvino-int8/`); see D3 | Not v1 target | Implemented for all v1 models | Implemented for all v1 models |
| TensorRT INT8 (`tensorrt_int8`) | Not applicable | Code path and fake-session tests only (`<model>-int8.engine`, built on the pod with `export(format="engine", int8=True, data="coco128.yaml")`); not run on a GPU | Implemented for all v1 models | Implemented for all v1 models |

## Core Commands

Run tests:

```bash
MPLCONFIGDIR=.tmp/matplotlib .venv/bin/python -m unittest discover -s tests
MPLCONFIGDIR=.tmp/matplotlib .venv/bin/python -m compileall src tests
```

Run the current suite:

```bash
TMPDIR=.tmp MPLCONFIGDIR=.tmp/matplotlib .venv/bin/edgecvbench benchmark-suite \
  --config configs/detection_v1.yaml \
  --data-dir data \
  --models-dir models \
  --outputs-root outputs \
  --max-images 100 \
  --warmup-iterations 20 \
  --measurement-iterations 100
```

Quick suite smoke run:

```bash
TMPDIR=.tmp MPLCONFIGDIR=.tmp/matplotlib .venv/bin/edgecvbench benchmark-suite \
  --config configs/detection_v1.yaml \
  --data-dir data \
  --models-dir models \
  --outputs-root outputs \
  --max-images 10 \
  --warmup-iterations 2 \
  --measurement-iterations 10
```

Run the full val2017 benchmark on Colab (one model per session, results saved to Google Drive): [../notebooks/colab_full_benchmark.ipynb](../notebooks/colab_full_benchmark.ipynb). Colab results must record the GPU in `system.json` and should only be compared against rows from the same GPU.

Regenerate a report from existing results:

```bash
TMPDIR=.tmp MPLCONFIGDIR=.tmp/matplotlib .venv/bin/edgecvbench report \
  --results outputs/suite-run-004/results.json
```

## Measurement Notes

Latency is the average time for one request to complete. It is reported in milliseconds per request and includes measured preprocessing, inference, and postprocessing work. Lower latency is better.

Throughput is the number of completed requests per second. It is reported as frames per second. Higher throughput is better.

Async execution can improve throughput by keeping a runtime busy with multiple in-flight requests, but per-request latency can increase because requests may wait inside the concurrent workload.

Smoke runs are useful for validating the pipeline, but they should not be presented as final benchmark results. Publishable results should use a consistent protocol, full COCO val2017, matching warmup/measurement settings, and recorded system metadata.

Latest 100-image `YOLOv8n` runtime validation summary: [YOLOv8n Validation Results](yolov8n-validation-results.md).

Latest 100-image `YOLOv10n` runtime validation summary: [YOLOv10n Validation Results](yolov10n-validation-results.md).

Full COCO val2017 `YOLOv8n` benchmark summary: [YOLOv8n COCO val2017 Results](yolov8n-coco-val2017-results.md).

The 100-image validation run has already validated the implemented `YOLOv8n` paths for OpenVINO CPU, ONNX Runtime CPU, ONNX Runtime CUDA, and TensorRT CUDA. The full COCO val2017 run has now established the publishable `YOLOv8n` baseline for the implemented runtime matrix.

The 100-image validation run has also validated the implemented `YOLOv10n` paths for OpenVINO CPU, ONNX Runtime CPU, ONNX Runtime CUDA, and TensorRT CUDA. The next major `YOLOv10n` milestone is the full publishable COCO val2017 benchmark run.

`RT-DETR-L` artifact-backed smoke validation completed successfully in `outputs/suite-run-066`: all 20 configured `RT-DETR-L` suite rows completed with no skipped or failed rows. This validates implementation support across OpenVINO CPU, ONNX Runtime CPU/CUDA, and TensorRT CUDA, but it is still a smoke run rather than a publishable benchmark result.

`YOLO26n` artifact-backed smoke validation completed successfully in `outputs/suite-run-067`: all 20 configured `YOLO26n` suite rows completed with no skipped or failed rows. This validates implementation support across OpenVINO CPU, ONNX Runtime CPU/CUDA, and TensorRT CUDA, but it is still a smoke run rather than a publishable benchmark result.

## Remaining YOLOv8n Goals

High-priority:

- review and publish the full COCO val2017 `YOLOv8n` result summary

Polish:

- group reports so skipped rows do not visually dominate completed rows
- document report highlighting policy in the public README
- add parameter counts next to the artifact size already recorded in result rows (`artifact_size_mb`)

## Broader V1 Goals

Next code-enablement milestone:

- no new model/runtime enablement milestone is active; the configured v1 model/runtime paths are implemented

Benchmark milestones:

- run the full publishable COCO val2017 benchmark for `YOLOv10n`
- run the full v1 matrix
- publish the first complete detection benchmark report

## Known Constraints

- Generated `data/`, `models/`, and `outputs/` contents are local runtime state and should not be committed.
- NVIDIA GPU benchmarking depends on host NVIDIA drivers and container GPU access.
- TensorRT support will depend on installed TensorRT libraries and compatible CUDA/NVIDIA hardware.
- Docker improves software reproducibility but does not make hardware performance portable.

## Accuracy and timing are separate passes

- Untimed accuracy pass over all loaded images at `evaluation.confidence_threshold` (0.001, max 300 detections); it writes `predictions.coco.json` and the metrics.
- Timed pass at the deployment threshold (`postprocess.confidence_threshold`, 0.25); nothing is scored.
- `benchmark-suite` runs accuracy once per model x runtime x device and reuses it across mode/concurrency rows (`accuracy_pass`: `run`/`reused`/`skipped`).
- `--skip-accuracy` / `--skip-timing` on `benchmark` and `benchmark-suite`; with `--skip-timing` the suite runs one row per model x runtime x device.
- Config `task` (default `detection`) selects an entry in `src/edgecvbench/tasks/`; new tasks register there.
- Rows record `evaluation_confidence_threshold`, `deployment_confidence_threshold`, `accuracy_pass`, `timing_pass`. Multi-stage models add `<stage>_mean_ms` columns.
- Earlier full-run AP numbers used the 0.25 threshold for scoring and are not comparable to results from this pass split.

## Grounding DINO Tiny export (task E4a)

- Model: `IDEA-Research/grounding-dino-tiny` (Hugging Face `transformers`), licence Apache-2.0.
- Script: `scripts/export/grounding_dino.py` (extra: `pip install .[gdino]`). Artifacts in `models/artifacts/grounding-dino-tiny/`: ONNX file, `prompt.json`, `parity_report.json`.
- Export works with standard tooling: legacy `torch.onnx.export` (opset 17), fixed 800x800 input (square resize, no padding mask). One fix was needed: the tracer records the encoder reference-point grid as float64, which ONNX Runtime's `GridSample` rejects, so the script casts the grid to the input dtype.
- Text handling: the text side (BERT, projection, phrase attention masks, position ids) is precomputed once for the fixed prompt and baked into the graph as constants. The graph takes only `pixel_values`; timing therefore EXCLUDES text encoding (a one-off cost).
- Prompt: the 80 COCO names joined as `name.` phrases tokenise to 195 tokens, under the 256 limit, so one chunk suffices. `src/edgecvbench/gdino_prompt.py` holds a greedy `chunk_names` / `merge_chunk_detections` for prompts that overflow (one graph per chunk, merge detections, then NMS).
- Parity caveat: the 900 decoder queries come from a top-k over near-tied encoder proposals, so index-wise ONNX vs PyTorch differences are large even when the detections agree. On 20 val2017 images (800x800, ORT CPU vs PyTorch CPU): index-wise max abs difference is 4.18 for logits and 0.885 for boxes; matching each PyTorch query scoring above 0.2 (364 queries) to its nearest ONNX query gives max abs box difference 4.4e-4 and max abs score difference 3.1e-3. Details are in `parity_report.json`.

## Depth task: Depth Anything V2 Small on NYU Depth V2 (task E3b)

- Config `configs/depth_v1.yaml` (`task: depth`), module `src/edgecvbench/tasks/depth.py`. Runtimes: ONNX Runtime CPU/CUDA, OpenVINO CPU, TensorRT FP16 CUDA (CUDA rows skip gracefully without a GPU). The OpenVINO IR is converted from the ONNX by `scripts/export/depth_anything_openvino.py` (FP32).
- Data: the 654-image NYU test split from E3a (`data/nyuv2`, in-painted labelled depth, uint16 millimetres). Records are read from `test_ids.json` (the first `--max-images` ids).
- Input: plain bicubic resize to 518x518 (no aspect preservation), RGB/255, ImageNet mean/std. Output: relative inverse depth `[1,518,518]`, larger = closer. The timed postprocess resizes it to the 480x640 GT resolution (bilinear). The accuracy pass saves those maps to `predictions.depth.npz` (float32, keyed by image id).
- Evaluation protocol (as implemented, per image, then averaged over images):
  - valid pixels: inside the Eigen crop (rows 45:471, cols 41:601) and `1e-3 < depth < 10 m` (mm converted to metres);
  - least-squares scale and shift in disparity space over valid pixels: `s * pred + t ~= 1 / gt_depth`;
  - the aligned disparity is clamped to `[1/10, 1/1e-3]` and inverted to depth;
  - AbsRel = mean(|d - d*| / d*); delta1 = fraction with max(d/d*, d*/d) < 1.25.
- Failed fits (fewer than two valid pixels, constant prediction, or scale <= 0) fall back to scale 0 and shift mean(1/gt), a constant-depth baseline. They are scored, not dropped, and counted in the `fit_failures` column.
- Comparison with the Depth Anything V2 paper's zero-shot relative-depth NYU numbers: not made. The paper's code for that table is not part of this repo, so crop, clamping and alignment details cannot be confirmed to match; treat our AbsRel/delta1 as this repo's own protocol.
- Shared-file edits: `Task` gained optional `load_records` and `write_predictions` hooks (used by depth, detection keeps the COCO defaults); `expected_artifact_path` honours a model's `artifact_files` mapping (the depth ONNX is `model.onnx`).

## D1: detection accuracy check (2026-12-01)

YOLOv8n, OpenVINO CPU FP32, sync, accuracy pass only, full COCO val2017 (5000 images), laptop, evaluation threshold 0.001.

- Measured: AP 0.3727, AP50 0.5256, AP75 0.4049 (`outputs/D1-yolov8n-openvino-cpu-val2017/results.json`).
- Published: Ultralytics YOLOv8n box mAP50-95 about 37.3 at 640. Source: Ultralytics YOLOv8 docs model table, quoted from memory, not re-fetched during this run.
- Before the fix: AP 0.3586 (`outputs/D1-yolov8n-openvino-cpu-val2017-before-fix`). Cause: single-class argmax plus class-agnostic NMS in `postprocess_yolo_output`. Now multi-label candidates with class-aware NMS, as Ultralytics validation does. Earlier YOLO-family AP numbers are not comparable.
- Command: `edgecvbench benchmark --config configs/detection_v1.yaml --model yolov8n --runtime openvino --device cpu --mode sync --skip-timing --max-images 5000 --output-dir outputs/D1-yolov8n-openvino-cpu-val2017`
- Sanity (200 images, `--skip-timing`): YOLOv10n AP 0.4353 (`outputs/D1-sanity-yolov10n-200`). YOLO26n and RT-DETR-L were still queued when this was written.

## D6: OpenVINO on the integrated GPU (2026-12-01): not available, no path added

- `openvino.Core().available_devices` on this laptop is `['CPU', 'GPU']`, but the `GPU` entry is the **NVIDIA GeForce 940MX** (`FULL_DEVICE_NAME` "NVIDIA GeForce 940MX (dGPU)"), reached through NVIDIA's OpenCL ICD (`/etc/OpenCL/vendors/nvidia.icd`). The 940MX is Maxwell (compute capability 5.0) and the project does not run GPU rows on it, so no `openvino`/`gpu` row was added.
- The Intel HD Graphics 620 (Kaby Lake GT2, `00:02.0`) is **not** exposed to OpenVINO: no Intel OpenCL/compute runtime (`intel-opencl-icd`, level-zero) is installed. Installing it needs a system package change, which was not made.
- Result: the laptop has no integrated-GPU benchmark group. Laptop rows stay CPU-only; GPU rows come from the single RunPod GPU.

## Repeats, system conditions and energy (task D4)

- `--repeats N` (`benchmark`, `benchmark-suite`, default 1) re-runs the whole timed pass N times, each with its own warmup. Rows report the MEDIAN across repeats for every numeric timing column (`latency_mean_ms`, `latency_median_ms`, percentiles, `throughput_fps`, stage means, energy), `repeats`, and `latency_mean_ms_stdev` = population standard deviation of the per-repeat `latency_mean_ms` (empty for N=1). The accuracy pass is not repeated.
- Rows record `governor_start`/`governor_end` (CPU governor of all online CPUs, or `mixed: ...`) and `cpu_temp_start_c`/`cpu_temp_end_c` (package temperature) around all repeats; missing sources read `unavailable: <reason>`. `system.json` also has `cpu_conditions_at_capture`.
- Energy: `power_mean_w`, `energy_j_per_frame`, `power_source`, measured over the measured window of each repeat (warmup excluded) and then medianed. `energy_j_per_frame` = energy in that window / measured requests completed; for async rows the window is the whole wall time (ramp-up and drain included), the same window as `throughput_fps`.
  - CPU rows: Intel RAPL package counter `/sys/class/powercap/intel-rapl:0/energy_uj` (wraparound handled with `max_energy_range_uj`). It is root-only on many machines; when unreadable the fields stay empty and `power_source` reads `unavailable: RAPL energy_uj not readable (permission denied)`. Never run the benchmark as root; to enable it, the owner can `chmod a+r` the file (resets on reboot).
  - CUDA rows: NVML (`nvidia-ml-py`), total-energy counter if supported, else power sampled every 50 ms in a background thread and integrated. Missing NVML records the reason. Untested on real hardware.

## D3: INT8 runtimes (2026-12-01)

- New runtimes `openvino_int8` (CPU, sync/async) and `tensorrt_int8` (CUDA, sync/async) for the four detection models. `detection_v1` now plans 140 rows (was 100). The SAM, depth and open-vocab configs are unchanged.
- **Calibration data:** Ultralytics `coco128.yaml`, 128 images from COCO **train2017**. val2017 is never used for calibration. Calibration uses the benchmark's own preprocessing.
- **`openvino_int8` method:** NNCF post-training quantization (`nncf.quantize`, `QuantizationPreset.MIXED`, `subset_size=128`) applied to the cached FP32 OpenVINO IR, not Ultralytics' int8 export, so the IR and preprocessing match the FP32 row. As in Ultralytics' own recipe, the Sigmoid ops and the detection head (name prefix of the last Sigmoid) stay float; a first run without that exclusion lost about 10.8 AP on `YOLOv8n` (50 images). RT-DETR-L uses `ModelType.TRANSFORMER`. Artifact: `models/artifacts/<id>/openvino-int8/`. Create with `prepare-models --export openvino_int8` (needs `pip install -e ".[int8,export]"` and a cached FP32 `openvino` artifact). The adapter is unchanged: `INFERENCE_PRECISION_HINT=f32` is still passed and runs fine on the INT8 IR; the value is recorded in results as `inference_precision_hint`.
- **`tensorrt_int8` method:** code path and fake-session tests only; no GPU here. On the pod, `prepare-models --export tensorrt_int8` calls Ultralytics `export(format="engine", int8=True, data="coco128.yaml")` and stores `<id>-int8.engine`.
- **Versions:** nncf 3.5.0, openvino 2026.5.0, ultralytics 8.4.224, numpy 2.5.5.
- **Smoke (50 val2017 images, `--skip-timing`, CPU sync, outputs in `outputs/D3-<model>-openvino[_int8]-acc/`):**

| Model | FP32 AP | INT8 AP | FP32 MB | INT8 MB |
| --- | ---: | ---: | ---: | ---: |
| YOLOv8n | 0.4478 | 0.4299 | 12.34 | 6.08 |
| YOLOv10n | 0.4114 | 0.4007 | 9.16 | 4.2 |
| YOLO26n | 0.4713 | 0.4669 | 9.64 | 3.56 |
| RT-DETR-L | 0.5944 | 0.5896 | 123.29 | 52.99 |

  The AP drops are from a 50-image sample, not publishable. The `YOLOv8n` drop (1.8 AP points) exceeds the 0.5 AP INT8 tolerance in the queue; the `YOLOv10n`, `YOLO26n` and `RT-DETR-L` drops are 1.1, 0.4 and 0.5 points. Re-check on the full val2017 run.

## D5: CNN peer near RT-DETR-L's size (2026-12-01): YOLOv8m

Fused parameter counts (Ultralytics `model.fuse()`, torch numel, same method as `scripts/count_params.py`) against RT-DETR-L's 32.148 M (`models/params.json`):

| Model | Params (M) | abs diff to RT-DETR-L (M) |
|---|---|---|
| yolov8l | 43.668 | 11.520 |
| **yolov8m** | **25.886** | **6.262** |
| yolo11l | 25.341 | 6.807 |
| yolo26l | 24.807 | 7.341 |
| yolov10l | 24.371 | 7.777 |
| yolo26m | 20.411 | 11.737 |
| yolo11m | 20.092 | 12.056 |
| yolov10b | 19.066 | 13.082 |
| yolov10m | 15.359 | 16.789 |

No Ultralytics YOLO sits within 6 M of 32.15 M; the closest is `yolov8m` (25.886 M), which is in the already-supported non-end-to-end YOLOv8 family (same head/postprocess config as `yolov8n`: class-aware multi-label NMS). It is a configured model with the same four exports; TensorRT engines are not built on the laptop, so those rows skip.

- Smoke (CPU sync, 10 images, warmup 2, 5 iterations): ONNX Runtime CPU AP 0.4739 (`outputs/D5-smoke-yolov8m-ort-cpu`), OpenVINO CPU AP 0.4739 (`outputs/D5-smoke-yolov8m-ov-cpu`); `params_m` 25.88608. Smoke numbers, not publishable.
- Accuracy sanity (50 images, `--skip-timing`, OpenVINO CPU): YOLOv8m AP 0.5639 (`outputs/D5-ap50-yolov8m-ov-cpu`) vs YOLOv8n AP 0.4478 on the same images (`outputs/D5-ap50-yolov8n-ov-cpu`).
- Row count formula: planned rows = models x (5 sync + 5 async x 4 concurrencies) = 5 x 25 = 125 for `detection_v1` (was 4 x 25 = 100).

## Pod run (task P1): `scripts/runpod_run.sh`

One script, run in the pod terminal from a fresh clone (`bash scripts/runpod_run.sh`). It relaunches itself in tmux (session `edgecv`), logs to `.pod_state/run.log`, and keeps a marker file per stage in `.pod_state/`, so a re-run resumes (`FORCE=1` redoes everything; stages can be named: `bash scripts/runpod_run.sh smoke cost`). Paths (`REPO`, `DATA`, `MODELS`, `OUT`) are variables at the top.

Stages:

1. **install**: `pip install -e ".[gpu,vision,tensorrt,export,sam,depth,gdino,int8]" openvino`, with the pod's torch pinned by a constraints file. The `esam` extra is skipped on purpose: it only serves the laptop-side EfficientViT-SAM export and pulls the CPU `onnxruntime` wheel. The script removes any CPU `onnxruntime`, then asserts that an ONNX Runtime session really loads `CUDAExecutionProvider` and that `tensorrt` imports; on failure it reinstalls `onnxruntime-gpu` pinned below 1.27 (CUDA 12 wheels).
2. **data**: `prepare-data` for COCO val2017 and NYU (`--download --strict`).
3. **models**: Ultralytics exports for the five detection models, one call per format so a failure costs one cell (`onnx openvino openvino_int8 tensorrt tensorrt_fp16 tensorrt_int8`). The E-model ONNX files come from the laptop:

   ```bash
   # laptop, repository root
   tar -C models --exclude=openvino --exclude='*.engine' -cf models-e.tar \
       artifacts/mobilesam artifacts/efficientvit-sam-l0 artifacts/depth-anything-v2-small artifacts/grounding-dino-tiny
   runpodctl send models-e.tar      # prints a code
   # pod: paste the code when the script asks (or run `runpodctl receive <code>` in the repo yourself)
   ```

   Then the script builds the OpenVINO IRs (`scripts/export/openvino_ir.py` for Grounding DINO, `depth_anything_openvino.py` for Depth Anything; the SAM models read ONNX directly), builds TensorRT FP16 engines with `edgecvbench build-engine --config ... --model ...` (names `encoder-fp16.engine` / `decoder-fp16.engine`, `depth-anything-v2-small-fp16.engine`, `grounding-dino-tiny-fp16.engine`; the SAM decoder's dynamic `num_points` profile is `tensorrt_shapes` in `configs/segmentation_v1.yaml`), and runs `scripts/count_params.py`.
4. **smoke**: every row of every config on 10 images with 2 warmup and 5 measured iterations. Failures are listed, not fatal.
5. **cost**: per config, model and device, a 100-image accuracy probe, plus one real GPU timing row per config; the projection is printed and the script waits for `continue`. A row whose projected full accuracy pass exceeds 20 minutes switches to the **first 500 ids**, and that label is part of its output directory name (`...-first-500-ids`) and of `.pod_state/accuracy_plan.tsv`. Say "first 500 images" wherever such a row is reported.
6. **full**: accuracy pass (`--skip-timing`, saves per-image predictions) for GPU and CPU rows, then GPU timing (`--skip-accuracy --repeats 3`, 20 warmup / 200 measured; sync, async 4, async 8). CPU rows are accuracy-only on the pod; CPU timing runs on the laptop (R2, sync and async 4). Async rows at concurrency 1 and 2 stay in the matrix but are not run under the speed policy.
7. **package**: tars `outputs/` into `pod-results.tar.gz` and prints `runpodctl send`.

Dry-run row counts (laptop, no GPU): `detection_v1` 175 (170 planned; the 5 skips are YOLOv8m `openvino_int8`, whose artifact is not built), `segmentation_v1` 8 (all planned, EfficientViT-SAM-L0 now declares `tensorrt_fp16`), `depth_v1` 12, `open_vocab_v1` 75 (70 planned; the 5 skips are Grounding DINO FP32 `tensorrt`, which is not built, only FP16).

Known pod-side unknowns: TensorRT handling of the MobileSAM decoder's data-dependent `masks` output shape (the adapter rejects unresolved output shapes, so those rows may fail), and Grounding DINO and Depth Anything under TensorRT, which were never run.
