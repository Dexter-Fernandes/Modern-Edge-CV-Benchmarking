# AGENTS.md

This file gives Codex enough project context to work efficiently in a fresh chat. Prefer this file over restating the full project history.

## Project

Modern Edge CV Benchmarking is a Docker-first object detection benchmark for deployment-aware comparison of model/runtime/device combinations.

V1 is detection-only. Configured models:

- `YOLOv8n`
- `YOLOv10n`
- `YOLO26n`
- `RT-DETR-L`

## Current State

Implemented paths:

- `YOLOv8n` ONNX Runtime CPU sync
- `YOLOv8n` ONNX Runtime CPU async
- `YOLOv8n` ONNX Runtime CUDA sync
- `YOLOv8n` ONNX Runtime CUDA async
- `YOLOv8n` OpenVINO CPU sync
- `YOLOv8n` OpenVINO CPU async
- `YOLOv8n` TensorRT CUDA sync
- `YOLOv8n` TensorRT CUDA async
- `YOLOv8n` TensorRT FP16 CUDA sync
- `YOLOv8n` TensorRT FP16 CUDA async
- `YOLOv10n` ONNX Runtime CPU sync
- `YOLOv10n` ONNX Runtime CPU async
- `YOLOv10n` ONNX Runtime CUDA sync
- `YOLOv10n` ONNX Runtime CUDA async
- `YOLOv10n` OpenVINO CPU sync
- `YOLOv10n` OpenVINO CPU async
- `YOLOv10n` TensorRT CUDA sync
- `YOLOv10n` TensorRT CUDA async
- `YOLOv10n` TensorRT FP16 CUDA sync
- `YOLOv10n` TensorRT FP16 CUDA async
- `YOLO26n` ONNX Runtime CPU sync
- `YOLO26n` ONNX Runtime CPU async
- `YOLO26n` ONNX Runtime CUDA sync
- `YOLO26n` ONNX Runtime CUDA async
- `YOLO26n` OpenVINO CPU sync
- `YOLO26n` OpenVINO CPU async
- `YOLO26n` TensorRT CUDA sync
- `YOLO26n` TensorRT CUDA async
- `YOLO26n` TensorRT FP16 CUDA sync
- `YOLO26n` TensorRT FP16 CUDA async
- `RT-DETR-L` ONNX Runtime CPU sync
- `RT-DETR-L` ONNX Runtime CPU async
- `RT-DETR-L` ONNX Runtime CUDA sync
- `RT-DETR-L` ONNX Runtime CUDA async
- `RT-DETR-L` OpenVINO CPU sync
- `RT-DETR-L` OpenVINO CPU async
- `RT-DETR-L` TensorRT CUDA sync
- `RT-DETR-L` TensorRT CUDA async
- `RT-DETR-L` TensorRT FP16 CUDA sync
- `RT-DETR-L` TensorRT FP16 CUDA async

Implemented infrastructure:

- COCO val2017 data preparation/validation
- model cache validation and opt-in export
- COCO AP metrics
- benchmark suite command
- `benchmark-suite` progress modes: `plain`, `json`, `off`, `tqdm`, and `rich`
- Rich progress uses one live dashboard with backend stderr capture so runtime warnings do not corrupt progress output
- graceful skipped rows
- ONNX Runtime CUDA provider availability detection
- TensorRT CUDA availability detection
- highlighted Markdown reports
- runtime/library version fields in result rows
- system metadata in `system.json`
- model-family routing for YOLO-family, YOLO end-to-end, and transformer-detector postprocessing
- artifact-backed `RT-DETR-L` smoke validation across all configured v1 runtime rows
- artifact-backed `YOLO26n` smoke validation across all configured v1 runtime rows

Also configured (D3, not in the list above): `openvino_int8` (CPU sync/async, NNCF INT8) and `tensorrt_int8` (CUDA sync/async, fake-tested only; engine built on the pod) for all four models. `detection_v1` now plans 140 rows (was 100).

Detailed status lives in `docs/status.md`.
The interview/learning narrative lives in `story.md`.

## Repo Conventions

- Follow existing CLI patterns in `src/edgecvbench/cli.py`.
- Follow benchmark dispatch patterns in `src/edgecvbench/benchmark.py`.
- Benchmark-suite orchestration lives in `src/edgecvbench/suite.py`.
- Report and CSV/Markdown generation lives in `src/edgecvbench/reporting.py`.
- Output directory naming/allocation lives in `src/edgecvbench/paths.py`.
- Implemented benchmark path support lives in `src/edgecvbench/support.py`; new runtime/device paths should extend this registry.
- Runtime adapters live in `src/edgecvbench/runtimes.py`.
- Model artifact helpers live in `src/edgecvbench/models.py`.
- System/library metadata lives in `src/edgecvbench/metadata.py`.
- Tests are under `tests/` and use `unittest`.
- Keep changes scoped to the current milestone.
- Update `story.md` when a milestone changes the project narrative, such as a new runtime path, benchmark capability, architecture cleanup, or important methodology decision. Keep entries concise and interview-focused; do not update it for tiny mechanical edits.
- Do not invent benchmark numbers.
- Do not commit generated runtime data.

Generated local state is ignored by git:

- `data/`
- `models/`
- `outputs/`
- `.tmp/`
- `.venv/`

## Output Naming

Single benchmark runs:

```text
outputs/[model]-[runtime]-[device]-run-[XXX]
```

Suite runs:

```text
outputs/suite-run-[XXX]
```

Run numbers are zero-padded and increment from existing matching directories.

## Standard Verification

Use these checks after code changes:

```bash
MPLCONFIGDIR=.tmp/matplotlib .venv/bin/python -m unittest discover -s tests
MPLCONFIGDIR=.tmp/matplotlib .venv/bin/python -m compileall src tests
```

Use `TMPDIR=.tmp` and `MPLCONFIGDIR=.tmp/matplotlib` for benchmark/export commands to keep temp/config writes inside the repo.

## Current Suite Command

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

The suite command should keep running when hardware, dependencies, artifacts, or implementation support are unavailable. Record those rows as `skipped` or `failed` with clear reasons.

## Next Major Goal

Run the full publishable COCO val2017 benchmark for `YOLOv10n`.

Near-term requirements:

- keep `benchmark-suite` from crashing on machines without GPU support
- keep warmup/measurement settings consistent across rows
- preserve recorded system metadata and runtime/library versions
- update README/status docs only where needed
- do not present smoke results as final publishable results

Benchmark follow-up:

- run the full v1 matrix after publishable `YOLOv10n` validation

## Good First Prompt In A New Chat

```text
Read AGENTS.md, docs/status.md, and story.md. Next milestone: run the full publishable COCO val2017 benchmark for YOLOv10n. Plan first, no code.
```
