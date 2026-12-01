# Modern Edge CV Benchmarking

Modern Edge CV Benchmarking is a Docker-first computer vision benchmarking project for evaluating whether modern object detection models are practical for low-latency edge deployment.

The project is being designed around one practical question: which detection model and inference runtime combination gives the best balance of accuracy, latency, throughput, model size, exportability, and deployment friction when tested under reproducible conditions?

## Current Status

This repository is still in active v1 development and does not publish final benchmark results yet. `YOLOv8n`, `YOLOv10n`, `YOLO26n`, and `RT-DETR-L` benchmark paths are implemented across OpenVINO CPU, ONNX Runtime CPU/CUDA, and TensorRT CUDA, with sync/async execution, COCO AP evaluation, suite-level execution, progress reporting, report highlighting, and runtime/library version fields in result rows. `YOLO26n` uses its default end-to-end detection head, `RT-DETR-L` uses model-family-specific preprocessing and postprocessing, and both have passed artifact-backed smoke validation; smoke results are not final publishable benchmark results.

Detailed implementation status, remaining milestones, and current benchmark commands live in [docs/status.md](docs/status.md).

## V1 Scope

The first version is detection-only and focuses on:

- `YOLOv8n`
- `YOLOv10n`
- `YOLO26n`
- `RT-DETR-L`
- `YOLOv8m` (CNN peer near RT-DETR-L's size; see `docs/status.md`)

The benchmark compares deployment-oriented dimensions:

- COCO detection accuracy: `AP`, `AP50`, `AP75`, `APs`, `APm`, and `APl`
- latency: mean, median, p95, and p99 milliseconds per request
- throughput: completed frames per second
- synchronous versus asynchronous inference
- CPU versus NVIDIA GPU execution where supported
- export success, artifact size, runtime compatibility, and deployment friction

## Quick Start

Create the local development environment:

```bash
make venv
source .venv/bin/activate
make deps-cpu
```

Install model download/export support when needed:

```bash
make deps-export
```

Validate the scaffold:

```bash
make smoke
make test
```

## Data And Models

Runtime state is kept out of git:

- `data/`: datasets such as COCO val2017
- `models/`: downloaded weights and exported artifacts
- `outputs/`: benchmark runs, suite reports, predictions, and system metadata

Prepare COCO val2017:

```bash
edgecvbench prepare-data \
  --dataset coco2017 \
  --data-dir data \
  --download
```

Prepare the first YOLOv8n artifacts:

```bash
edgecvbench prepare-models \
  --config configs/detection_v1.yaml \
  --models-dir models \
  --model yolov8n \
  --download \
  --export onnx openvino
```

## Running Benchmarks

Run a single benchmark:

```bash
edgecvbench benchmark \
  --config configs/detection_v1.yaml \
  --data-dir data \
  --models-dir models \
  --outputs-root outputs \
  --model yolov8n \
  --runtime onnxruntime \
  --device cpu \
  --mode sync \
  --max-images 100
```

Run the currently runnable suite:

```bash
edgecvbench benchmark-suite \
  --config configs/detection_v1.yaml \
  --data-dir data \
  --models-dir models \
  --outputs-root outputs \
  --max-images 100 \
  --warmup-iterations 20 \
  --measurement-iterations 100
```

The suite command expands the config matrix, runs supported rows sequentially, and records unavailable or unimplemented rows as `skipped` with a reason instead of crashing the whole run.

Suite progress output can be selected with `--progress plain|json|off|tqdm|rich`.

## Implementation Layout

The CLI is intentionally thin: `reporting.py` owns CSV/Markdown reports, `suite.py` owns `benchmark-suite` orchestration, `paths.py` owns output directory allocation, and `support.py` owns the implemented benchmark path registry. Future model/runtime paths should extend the registry when they are implemented.

## Outputs

Single benchmark runs use:

```text
outputs/[model]-[runtime]-[device]-run-[XXX]
```

Suite runs use:

```text
outputs/suite-run-[XXX]
```

Expected artifacts include:

- `results.json`
- `results.csv`
- `report.md`
- `system.json`
- `predictions.coco.json` for completed benchmark rows

## Docker

Docker is the preferred path for reproducible benchmark runs, while `.venv` is used for local development.

Build images:

```bash
make docker-build-cpu
make docker-build-gpu
```

NVIDIA GPU benchmarking requires a compatible host NVIDIA driver, Docker GPU access, and the NVIDIA Container Toolkit. Docker makes the software stack portable, but it does not remove host GPU driver requirements.
