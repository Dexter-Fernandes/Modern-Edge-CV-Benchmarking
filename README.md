# Modern Edge CV Benchmarking

Modern Edge CV Benchmarking is a Docker-first computer vision benchmarking project for evaluating whether modern object detection models are practical for low-latency edge deployment.

The project is being designed around one practical question: which detection model and inference runtime combination gives the best balance of accuracy, latency, throughput, model size, exportability, and deployment friction when tested under reproducible conditions?

## Status

**Scaffolding**

This repository is not yet a completed benchmark and does not currently publish benchmark results. The current scaffold includes the Python package layout, local virtual environment support, v1 detection config, Docker image definitions, CLI command surface, COCO val2017 data validation/download support, model cache validation with opt-in weight download/export hooks, `YOLOv8n` CPU sync/async benchmark paths for ONNX Runtime and OpenVINO, and COCO AP evaluation for benchmark outputs.

No accuracy or latency numbers in this repository should be treated as measured results until they are produced by the benchmark runner and stored in the generated output reports.

## V1 Scope

The first version is intentionally focused on object detection so the project can produce a complete, repeatable, resume-ready benchmark before expanding to segmentation, depth estimation, or open-vocabulary vision.

Planned v1 models:

- `YOLOv8n`
- `YOLOv10n`
- `RT-DETR-L`

`RT-DETR-L` is included as a larger transformer-based detector for architectural contrast. It should not be interpreted as a tiny edge model in the same category as the nano YOLO variants.

## Benchmark Goals

The benchmark will compare each model across deployment-oriented dimensions:

- **Accuracy**: COCO detection metrics, including AP, AP50, AP75, APs, APm, and APl
- **Latency**: mean, median, p95, and p99 inference latency
- **Throughput**: frames per second under synchronous and asynchronous execution
- **Runtime behavior**: sync inference versus async/multi-request inference
- **Device behavior**: CPU execution versus NVIDIA GPU execution where supported
- **Model footprint**: source weight size, ONNX artifact size, and TensorRT engine size where applicable
- **Exportability**: whether each model successfully exports to deployment formats
- **Deployment suitability**: runtime compatibility, setup friction, and unsupported combinations

### COCO AP Size Metrics

The benchmark will use COCO-style object detection evaluation so the report can include object-size-specific precision metrics:

- `APs`: Average Precision for small objects, less than 32 x 32 pixels
- `APm`: Average Precision for medium objects, from 32 x 32 to 96 x 96 pixels
- `APl`: Average Precision for large objects, greater than 96 x 96 pixels

These metrics are important because edge deployments often care not only about overall AP, but also about whether small or distant objects remain detectable after export and runtime optimization.

### Latency and Throughput

Latency measures how long one inference request takes to finish. In this project, latency is reported in milliseconds per request and includes the measured preprocessing, inference, and postprocessing work. Lower latency is better when a deployment needs fast per-frame response.

Throughput measures how many requests complete per second. In this project, throughput is reported as frames per second. Higher throughput is better when a deployment needs to process more images over time.

Synchronous and asynchronous runs can show different tradeoffs. Async execution may improve throughput by keeping the runtime busy with multiple in-flight requests, but individual request latency can increase because requests may spend more time waiting inside the concurrent workload.

## Runtime Matrix

The planned v1 benchmark matrix is:

| Runtime | CPU | NVIDIA GPU | Sync | Async |
| --- | --- | --- | --- | --- |
| OpenVINO | Implemented for `YOLOv8n` sync/async | Not v1 target | Implemented for `YOLOv8n` | Implemented for `YOLOv8n` via `AsyncInferQueue` |
| ONNX Runtime | Implemented for `YOLOv8n` sync/async | Planned via CUDA Execution Provider | Implemented for `YOLOv8n` | Implemented for `YOLOv8n` via application-level concurrency |
| TensorRT | Not applicable | Planned | Planned | Planned via CUDA stream execution |

Unsupported runtime/device combinations will be reported as skipped rather than hidden. This matters because deployment feasibility is part of the benchmark, not just raw performance.

## Docker-First Workflow

The project will be designed to run through Docker so the software environment is reproducible across systems. Hardware will still affect performance, so each benchmark run will record system metadata alongside the results.

For local development, v1 includes a Python virtual environment setup. The virtual environment is for editing, testing, and running the CLI during development; Docker remains the preferred path for reproducible benchmark runs.

Local development setup:

```bash
make venv
source .venv/bin/activate
edgecvbench --help
```

First-run CPU inference dependencies:

```bash
make deps-cpu
```

Model download/export support is a separate opt-in extra because it pulls heavier training/export dependencies. The helper installs CPU-only PyTorch before installing the export extra:

```bash
make deps-export
```

Scaffold checks:

```bash
make smoke
make test
```

Mounted workspace directories:

- `data/`: datasets such as COCO val2017
- `models/`: runtime-created cache for downloaded weights, exported ONNX files, and TensorRT engines; ignored by git
- `outputs/`: benchmark results, reports, and system metadata

Container variants:

- **CPU image**: OpenVINO CPU and ONNX Runtime CPU
- **GPU image**: ONNX Runtime CUDA scaffold, with TensorRT CUDA support to be pinned during the GPU execution milestone

Docker image builds:

```bash
make docker-build-cpu
make docker-build-gpu
```

NVIDIA GPU benchmarking will require a working host NVIDIA driver, Docker GPU access, and the NVIDIA Container Toolkit. Docker makes the software stack portable, but it does not remove the need for compatible GPU drivers on the host machine.

## CLI Workflow

The scaffold exposes the intended command-line workflow. COCO val2017 layout validation, model cache validation, `YOLOv8n` ONNX Runtime CPU sync/async inference, `YOLOv8n` OpenVINO CPU sync/async inference, and COCO AP metric calculation are implemented. Additional runtime/device/model combinations will be filled in during later milestones.

```bash
edgecvbench prepare-data \
  --dataset coco2017 \
  --data-dir /data
```

The default `prepare-data` command validates the mounted data cache and writes `dataset_manifest.json`. To download COCO val2017 into the cache, opt in explicitly:

```bash
edgecvbench prepare-data \
  --dataset coco2017 \
  --data-dir /data \
  --download
```

To make missing data a failing check, add `--strict`.

```bash
edgecvbench prepare-models \
  --config configs/detection_v1.yaml \
  --models-dir /models
```

The default `prepare-models` command validates the mounted model cache and writes `model_manifest.json`. Use `--model` to prepare a single model, or repeat it for multiple models. To download source weights, opt in explicitly:

```bash
edgecvbench prepare-models \
  --config configs/detection_v1.yaml \
  --models-dir /models \
  --model yolov8n \
  --download
```

To export deployment artifacts after weights are present, request the target format:

```bash
edgecvbench prepare-models \
  --config configs/detection_v1.yaml \
  --models-dir /models \
  --model yolov8n \
  --export onnx
```

Supported export requests are `onnx`, `openvino`, `tensorrt`, or `all`. To make missing weights or artifacts a failing check, add `--strict`.

```bash
edgecvbench benchmark \
  --config configs/detection_v1.yaml \
  --data-dir /data \
  --models-dir /models \
  --outputs-root /outputs \
  --model yolov8n \
  --runtime onnxruntime \
  --device cpu \
  --mode sync \
  --dry-run
```

The first real sync benchmark path is:

```bash
edgecvbench benchmark \
  --config configs/detection_v1.yaml \
  --data-dir /data \
  --models-dir /models \
  --outputs-root /outputs \
  --model yolov8n \
  --runtime onnxruntime \
  --device cpu \
  --mode sync \
  --max-images 10
```

The matching async benchmark path adds the async mode and request concurrency:

```bash
edgecvbench benchmark \
  --config configs/detection_v1.yaml \
  --data-dir /data \
  --models-dir /models \
  --outputs-root /outputs \
  --model yolov8n \
  --runtime onnxruntime \
  --device cpu \
  --mode async \
  --concurrency 4 \
  --max-images 10
```

These paths require COCO val2017 files, `models/artifacts/yolov8n/yolov8n.onnx`, and the CPU/vision Python dependencies.

The first OpenVINO CPU benchmark paths are:

```bash
edgecvbench prepare-models \
  --config configs/detection_v1.yaml \
  --models-dir /models \
  --model yolov8n \
  --export openvino

edgecvbench benchmark \
  --config configs/detection_v1.yaml \
  --data-dir /data \
  --models-dir /models \
  --outputs-root /outputs \
  --model yolov8n \
  --runtime openvino \
  --device cpu \
  --mode sync \
  --max-images 10

edgecvbench benchmark \
  --config configs/detection_v1.yaml \
  --data-dir /data \
  --models-dir /models \
  --outputs-root /outputs \
  --model yolov8n \
  --runtime openvino \
  --device cpu \
  --mode async \
  --concurrency 4 \
  --max-images 10
```

These paths require `models/artifacts/yolov8n/openvino` in addition to the same COCO and CPU/vision dependencies.

When `--output-dir` is omitted, benchmark runs are written using this convention:

```text
outputs/[model]-[runtime]-[device]-run-[XXX]
```

The run number increments from the highest existing directory with the same prefix. It is padded to at least three digits, such as `001`, `002`, `023`, and `100`. For example, if `outputs/yolov8n-onnxruntime-cpu-run-023` exists, the next matching run becomes `outputs/yolov8n-onnxruntime-cpu-run-024`.

```bash
edgecvbench report --results /outputs/yolov8n-onnxruntime-cpu-run-001/results.json
```

The `benchmark --dry-run` path writes `results.json` and `system.json` without running inference. Real benchmark runs write COCO-format predictions and fill `AP`, `AP50`, `AP75`, `APs`, `APm`, and `APl` for the evaluated image subset. The `report` command turns `results.json` into `results.csv` and `report.md`.

To run every configured row that is currently runnable on the host, use the suite command:

```bash
edgecvbench benchmark-suite \
  --config configs/detection_v1.yaml \
  --data-dir /data \
  --models-dir /models \
  --outputs-root /outputs \
  --max-images 100
```

The suite command expands the benchmark matrix from the config, runs supported rows sequentially, and writes a combined suite report under `outputs/suite-run-[XXX]`. Rows that cannot run on the current machine are recorded as `skipped` with a reason, such as missing model artifacts, unavailable CUDA/NVIDIA GPU support, unsupported runtime/device combinations, or benchmark paths that have not been implemented yet. This keeps the suite usable as new models and runtimes are added.

## Expected Outputs

Each benchmark run is expected to produce:

- `results.json`: machine-readable benchmark results
- `results.csv`: tabular results for analysis and plotting
- `report.md`: human-readable comparison report
- `system.json`: host, Docker, runtime, CPU, GPU, driver, and library metadata
- `predictions.coco.json`: COCO-format detections used for AP evaluation

Suite runs produce the same `results.json`, `results.csv`, `report.md`, and `system.json` files at the suite level. Individual completed benchmark rows also produce their own run directories and prediction files.

Completed result rows include runtime and library version fields such as `python_version`, `runtime_version`, `numpy_version`, `opencv_version`, `pycocotools_version`, and `ultralytics_version`. This keeps key reproducibility details visible in `results.json` and `results.csv`, not only in `system.json`.

The final report should make it easy to compare:

- model versus model
- runtime versus runtime
- CPU versus NVIDIA GPU
- synchronous versus asynchronous inference
- accuracy versus latency and throughput
- export success versus deployment friction

## YOLOv8n Completion Goals

The `YOLOv8n` CPU benchmark paths are implemented and currently cover:

- ONNX Runtime CPU sync
- ONNX Runtime CPU async
- OpenVINO CPU sync
- OpenVINO CPU async
- COCO AP metrics
- latency and throughput reporting
- suite-level execution
- graceful skipped rows
- highlighted report tables

Remaining `YOLOv8n` goals:

- ONNX Runtime CUDA sync
- ONNX Runtime CUDA async
- TensorRT CUDA sync
- TensorRT CUDA async
- TensorRT engine export and validation
- GPU hardware and dependency detection instead of generic skip messages
- Docker GPU execution validation
- a full publishable COCO val2017 benchmark run with consistent settings

Optional `YOLOv8n` polish:

- group reports so skipped rows do not visually dominate completed rows
- document the report highlighting policy for higher-is-better and lower-is-better columns
- add model artifact sizes to result rows

## V1 Execution Plan

The v1 build should progress in small, testable slices:

1. **Project scaffold**: create the Python package, local `.venv` setup, CLI entrypoint, config directory, Docker files, and standard workspace folders.
2. **Benchmark config**: define the detection v1 matrix for models, runtimes, devices, image size, batch size, and async concurrency.
3. **Docker baseline**: build CPU and GPU container targets that run with mounted data, model, and output caches.
4. **Data preparation**: validate the COCO val2017 layout and optionally download missing archives.
5. **Model preparation**: validate the model cache and optionally download weights or export deployment artifacts.
6. **First vertical slice**: complete one end-to-end path with `YOLOv8n`, ONNX export, ONNX Runtime CPU, sync inference, a small COCO sample, and JSON output.
7. **Runtime adapters**: add common interfaces for OpenVINO CPU, ONNX Runtime CPU, ONNX Runtime CUDA, and TensorRT CUDA.
8. **Sync vs async runner**: implement blocking single-request timing and multi-request async/concurrency timing.
9. **COCO evaluation**: convert predictions to COCO detection format and calculate the required accuracy metrics.
10. **System metadata**: record host, Docker, runtime, CPU, GPU, driver, and library details for every run.
11. **Reports**: generate machine-readable results, tabular summaries, and a human-readable comparison report.
12. **Full v1 benchmark run**: execute the complete detection matrix and mark unsupported combinations as skipped.

## Measurement Protocol

The default v1 protocol will use:

- COCO val2017 for detection accuracy
- batch size 1 to reflect low-latency camera-stream inference
- image size 640 for the initial detector comparison
- synchronous single-request inference
- asynchronous inference with request/concurrency counts such as 1, 2, 4, and 8
- repeatable warmup and measurement phases
- explicit recording of skipped or failed export/runtime combinations

For quick development and CI checks, the benchmark may also support small sample runs. Those smoke-test runs are useful for validating the pipeline, but they should not be presented as final model-quality results.

## Why This Project

Choosing a computer vision model for production is rarely a pure accuracy decision. A model that performs well in research settings may be too slow for edge inference, too large to deploy comfortably, difficult to export, or poorly suited to the available runtime.

This project exists to benchmark those tradeoffs directly. Instead of asking which model is best in the abstract, it asks which model is best under specific deployment constraints:

- the fastest model that still clears a quality threshold
- the strongest accuracy option within a latency budget
- the best throughput option under async execution
- the most portable model across export and inference runtimes
- the model with the least deployment friction for a target CPU or NVIDIA GPU system

## Future Expansion

After the detection benchmark is complete, the project may expand to additional modern CV model families and tasks, including:

- `EfficientViT`
- `Grounding DINO`
- `MobileSAM`
- `Depth Anything v2`
- segmentation
- depth estimation
- open-vocabulary visual understanding

These are intentionally out of scope for v1 so the first release can focus on a complete, reproducible object detection benchmark.

## Roadmap

Near-term milestones:

- validate the benchmark package, local `.venv`, Docker images, COCO data preparation, and model cache preparation
- validate the `YOLOv8n` ONNX Runtime and OpenVINO CPU sync/async vertical slices against real COCO/model artifacts
- expand the matrix to `YOLOv10n` and `RT-DETR-L`
- add NVIDIA GPU and TensorRT execution support
- publish the first full detection benchmark results
