# YOLOv10n Validation Results

This page summarizes the latest 100-image validation/smoke benchmark for the implemented
`YOLOv10n` runtime matrix. These results are useful for engineering validation, but they are
not final publishable COCO results. Publishable results should use the full COCO val2017 split
with a locked environment and repeatable run protocol.

Source run: `outputs/suite-run-035` local validation output.

## Scope

The validation run covers the implemented `YOLOv10n` paths:

- OpenVINO CPU sync and async
- ONNX Runtime CPU sync and async
- ONNX Runtime CUDA sync and async
- TensorRT CUDA sync and async

## Protocol

Command:

```bash
TMPDIR=.tmp MPLCONFIGDIR=.tmp/matplotlib .venv/bin/edgecvbench benchmark-suite \
  --config configs/detection_v1.yaml \
  --data-dir data \
  --models-dir models \
  --outputs-root outputs \
  --model yolov10n \
  --max-images 100 \
  --warmup-iterations 20 \
  --measurement-iterations 100
```

Before the successful validation run, `YOLOv10n` artifacts were prepared with:

```bash
TMPDIR=.tmp MPLCONFIGDIR=.tmp/matplotlib .venv/bin/edgecvbench prepare-models \
  --config configs/detection_v1.yaml \
  --models-dir models \
  --model yolov10n \
  --download \
  --export onnx openvino tensorrt \
  --strict
```

## Completed Paths

- OpenVINO CPU sync
- OpenVINO CPU async
- ONNX Runtime CPU sync
- ONNX Runtime CPU async
- ONNX Runtime CUDA sync
- ONNX Runtime CUDA async
- TensorRT CUDA sync
- TensorRT CUDA async

## Summary

- Completed paths: OpenVINO CPU, ONNX Runtime CPU, ONNX Runtime CUDA, and TensorRT CUDA,
  each with sync and async modes.
- Accuracy was stable across all completed rows: every row reported `AP=0.3721`,
  `AP50=0.4780`, `AP75=0.3968`, and `469` detections.
- Size-specific AP was also stable: `APs=0.1235`, `APm=0.4653`, and `APl=0.5170`.
- TensorRT CUDA is the fastest validated backend in this smoke benchmark.

## Best Rows

| Category | Runtime | Device | Mode | Concurrency | Value |
| --- | --- | --- | --- | ---: | ---: |
| Best latency | TensorRT | CUDA | sync | 1 | 11.3223 ms |
| Best throughput | TensorRT | CUDA | async | 8 | 120.6673 FPS |

## Completed Matrix

| Runtime | Device | Mode | Concurrency | AP | AP50 | AP75 | APs | APm | APl | Latency mean ms | Throughput FPS |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenVINO | CPU | sync | 1 | 0.3721 | 0.4780 | 0.3968 | 0.1235 | 0.4653 | 0.5170 | 39.8218 | 25.1036 |
| OpenVINO | CPU | async | 1 | 0.3721 | 0.4780 | 0.3968 | 0.1235 | 0.4653 | 0.5170 | 78.0786 | 24.8778 |
| OpenVINO | CPU | async | 2 | 0.3721 | 0.4780 | 0.3968 | 0.1235 | 0.4653 | 0.5170 | 112.7898 | 25.4879 |
| OpenVINO | CPU | async | 4 | 0.3721 | 0.4780 | 0.3968 | 0.1235 | 0.4653 | 0.5170 | 188.4785 | 25.4299 |
| OpenVINO | CPU | async | 8 | 0.3721 | 0.4780 | 0.3968 | 0.1235 | 0.4653 | 0.5170 | 346.5501 | 24.4339 |
| ONNX Runtime | CPU | sync | 1 | 0.3721 | 0.4780 | 0.3968 | 0.1235 | 0.4653 | 0.5170 | 63.1597 | 15.8283 |
| ONNX Runtime | CPU | async | 1 | 0.3721 | 0.4780 | 0.3968 | 0.1235 | 0.4653 | 0.5170 | 68.8687 | 14.4823 |
| ONNX Runtime | CPU | async | 2 | 0.3721 | 0.4780 | 0.3968 | 0.1235 | 0.4653 | 0.5170 | 107.7399 | 18.4426 |
| ONNX Runtime | CPU | async | 4 | 0.3721 | 0.4780 | 0.3968 | 0.1235 | 0.4653 | 0.5170 | 232.7639 | 17.0110 |
| ONNX Runtime | CPU | async | 8 | 0.3721 | 0.4780 | 0.3968 | 0.1235 | 0.4653 | 0.5170 | 508.7433 | 15.5380 |
| ONNX Runtime | CUDA | sync | 1 | 0.3721 | 0.4780 | 0.3968 | 0.1235 | 0.4653 | 0.5170 | 14.8039 | 67.4845 |
| ONNX Runtime | CUDA | async | 1 | 0.3721 | 0.4780 | 0.3968 | 0.1235 | 0.4653 | 0.5170 | 14.7269 | 67.1989 |
| ONNX Runtime | CUDA | async | 2 | 0.3721 | 0.4780 | 0.3968 | 0.1235 | 0.4653 | 0.5170 | 22.3393 | 88.2676 |
| ONNX Runtime | CUDA | async | 4 | 0.3721 | 0.4780 | 0.3968 | 0.1235 | 0.4653 | 0.5170 | 45.4821 | 86.2539 |
| ONNX Runtime | CUDA | async | 8 | 0.3721 | 0.4780 | 0.3968 | 0.1235 | 0.4653 | 0.5170 | 90.5366 | 85.2992 |
| TensorRT | CUDA | sync | 1 | 0.3721 | 0.4780 | 0.3968 | 0.1235 | 0.4653 | 0.5170 | 11.3223 | 88.2255 |
| TensorRT | CUDA | async | 1 | 0.3721 | 0.4780 | 0.3968 | 0.1235 | 0.4653 | 0.5170 | 11.5641 | 85.1678 |
| TensorRT | CUDA | async | 2 | 0.3721 | 0.4780 | 0.3968 | 0.1235 | 0.4653 | 0.5170 | 16.6209 | 117.1795 |
| TensorRT | CUDA | async | 4 | 0.3721 | 0.4780 | 0.3968 | 0.1235 | 0.4653 | 0.5170 | 32.3587 | 117.5072 |
| TensorRT | CUDA | async | 8 | 0.3721 | 0.4780 | 0.3968 | 0.1235 | 0.4653 | 0.5170 | 60.6751 | 120.6673 |

## Interpretation

The validation run shows that all implemented `YOLOv10n` deployment paths preserve the same
measured accuracy on the 100-image slice. The GPU backends are materially faster than CPU
backends, and TensorRT CUDA is the strongest validated path for both latency and throughput.

The async rows show the expected tradeoff: throughput generally improves with higher
concurrency, while per-request latency increases as more requests are in flight.

## Next Step

Run the full publishable COCO val2017 benchmark for `YOLOv10n` with the same discipline used
for the `YOLOv8n` full COCO result: full split, consistent settings, recorded system metadata,
and a separate publishable results page.
