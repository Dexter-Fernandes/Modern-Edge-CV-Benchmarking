# YOLOv8n Validation Results

This page summarizes the latest 100-image validation/smoke benchmark for the implemented
`YOLOv8n` runtime matrix. These results are useful for engineering validation, but they are
not final publishable COCO results. Publishable results should use the full COCO val2017 split
with a locked environment and repeatable run protocol.

Source run: `outputs/suite-run-022` local validation output.

## Summary

- Completed paths: OpenVINO CPU, ONNX Runtime CPU, ONNX Runtime CUDA, and TensorRT CUDA,
  each with sync and async modes.
- Accuracy was stable across all completed rows: every row reported `AP=0.3556`,
  `AP50=0.4503`, and `553` detections.
- ONNX Runtime CUDA async AP drift is fixed: CUDA sync and async concurrency `1/2/4/8`
  all matched the same AP and detection count.
- TensorRT CUDA is the fastest validated backend in this smoke benchmark.

## Best Rows

| Category | Runtime | Device | Mode | Concurrency | Value |
| --- | --- | --- | --- | ---: | ---: |
| Best latency | TensorRT | CUDA | sync | 1 | 10.7818 ms |
| Best throughput | TensorRT | CUDA | async | 8 | 144.2347 FPS |

Focused TensorRT rerun `outputs/suite-run-024` confirmed the same pattern for TensorRT rows:
`AP=0.3556` across sync/async, best TensorRT latency at async concurrency `1`
(`10.7831 ms`), and best TensorRT throughput at async concurrency `8` (`144.1535 FPS`).

## Completed Matrix

| Runtime | Device | Mode | Concurrency | AP | Latency mean ms | Throughput FPS |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| OpenVINO | CPU | sync | 1 | 0.3556 | 52.0226 | 19.2174 |
| OpenVINO | CPU | async | 1 | 0.3556 | 100.8119 | 19.4122 |
| OpenVINO | CPU | async | 2 | 0.3556 | 143.5718 | 20.2484 |
| OpenVINO | CPU | async | 4 | 0.3556 | 253.2886 | 19.0303 |
| OpenVINO | CPU | async | 8 | 0.3556 | 399.0726 | 21.2886 |
| ONNX Runtime | CPU | sync | 1 | 0.3556 | 73.6301 | 13.5774 |
| ONNX Runtime | CPU | async | 1 | 0.3556 | 58.6097 | 17.0150 |
| ONNX Runtime | CPU | async | 2 | 0.3556 | 122.0105 | 16.2808 |
| ONNX Runtime | CPU | async | 4 | 0.3556 | 209.3573 | 18.9161 |
| ONNX Runtime | CPU | async | 8 | 0.3556 | 524.9427 | 14.9886 |
| ONNX Runtime | CUDA | sync | 1 | 0.3556 | 13.1805 | 75.7935 |
| ONNX Runtime | CUDA | async | 1 | 0.3556 | 14.3087 | 69.1864 |
| ONNX Runtime | CUDA | async | 2 | 0.3556 | 20.9830 | 94.0998 |
| ONNX Runtime | CUDA | async | 4 | 0.3556 | 42.1156 | 93.3694 |
| ONNX Runtime | CUDA | async | 8 | 0.3556 | 85.6284 | 90.5087 |
| TensorRT | CUDA | sync | 1 | 0.3556 | 10.7818 | 92.6589 |
| TensorRT | CUDA | async | 1 | 0.3556 | 11.4011 | 86.5706 |
| TensorRT | CUDA | async | 2 | 0.3556 | 15.4709 | 126.8340 |
| TensorRT | CUDA | async | 4 | 0.3556 | 27.1030 | 143.7951 |
| TensorRT | CUDA | async | 8 | 0.3556 | 53.3521 | 144.2347 |

## Interpretation

The validation run shows that all implemented deployment paths preserve the same measured
accuracy on the 100-image slice. The GPU backends are materially faster than CPU backends, and
TensorRT CUDA is the strongest validated path for both latency and throughput.

The async rows show the expected tradeoff: throughput generally improves with higher
concurrency, while per-request latency increases as more requests are in flight.
