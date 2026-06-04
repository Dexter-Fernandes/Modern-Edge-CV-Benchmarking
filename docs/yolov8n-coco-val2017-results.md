# YOLOv8n COCO val2017 Results

This page summarizes the full COCO val2017 benchmark for the implemented `YOLOv8n`
runtime matrix. Unlike the 100-image validation run, this run evaluated all 5,000
COCO val2017 images and is the publishable `YOLOv8n` baseline for the current
repository state.

Source run: `outputs/suite-run-029`.

## Protocol

Command:

```bash
TMPDIR=.tmp MPLCONFIGDIR=.tmp/matplotlib .venv/bin/edgecvbench benchmark-suite \
  --config configs/detection_v1.yaml \
  --data-dir data \
  --models-dir models \
  --outputs-root outputs \
  --model yolov8n \
  --max-images 5000 \
  --warmup-iterations 20 \
  --measurement-iterations 5000
```

The run used commit `9936e222d637b914d1ee93edcefcf694b5c7c033` and was created at
`2026-06-04T22:43:59.221221+00:00`.

Preflight checks completed before the run:

- `ruff check src tests`
- `python -m unittest discover -s tests`
- `python -m compileall src tests`
- `edgecvbench inspect-config --config configs/detection_v1.yaml`
- `edgecvbench prepare-data --dataset coco2017 --data-dir data --strict`
- `edgecvbench prepare-models --config configs/detection_v1.yaml --models-dir models --model yolov8n --export onnx openvino tensorrt --strict`
- CUDA/TensorRT hardware and runtime visibility checks

## Environment

- OS: Linux `6.2.0-35-generic` on `x86_64`
- Python: `3.10.12`
- GPU: NVIDIA GeForce GTX 1660 Ti, driver `535.309.01`, 6144 MiB VRAM
- NumPy: `2.2.6`
- OpenCV: `4.13.0`
- ONNX Runtime: `1.23.2`
- OpenVINO: `2026.2.0-21903-52ddc073857-releases/2026/2`
- pycocotools: `2.0.11`
- Ultralytics: `8.4.60`

## Summary

- Completed rows: 20
- Skipped rows: 0
- Failed rows: 0
- Accuracy was stable across all completed rows: every row reported `AP=0.3115`,
  `AP50=0.4203`, `AP75=0.3426`, and `26386` detections.
- Best latency: TensorRT CUDA async concurrency `1` at `11.9713 ms`.
- Best throughput: TensorRT CUDA async concurrency `4` at `132.9852 FPS`.
- TensorRT CUDA was the fastest backend in this full COCO val2017 run.

## Results

| Runtime | Device | Mode | Concurrency | AP | AP50 | AP75 | APs | APm | APl | Latency mean ms | Throughput FPS |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenVINO | CPU | sync | 1 | 0.3115 | 0.4203 | 0.3426 | 0.1092 | 0.3422 | 0.4747 | 63.7053 | 15.6931 |
| OpenVINO | CPU | async | 1 | 0.3115 | 0.4203 | 0.3426 | 0.1092 | 0.3422 | 0.4747 | 122.1204 | 16.1199 |
| OpenVINO | CPU | async | 2 | 0.3115 | 0.4203 | 0.3426 | 0.1092 | 0.3422 | 0.4747 | 153.6739 | 19.1496 |
| OpenVINO | CPU | async | 4 | 0.3115 | 0.4203 | 0.3426 | 0.1092 | 0.3422 | 0.4747 | 250.4615 | 19.7272 |
| OpenVINO | CPU | async | 8 | 0.3115 | 0.4203 | 0.3426 | 0.1092 | 0.3422 | 0.4747 | 447.0817 | 19.9826 |
| ONNX Runtime | CPU | sync | 1 | 0.3115 | 0.4203 | 0.3426 | 0.1092 | 0.3422 | 0.4747 | 71.3497 | 14.0115 |
| ONNX Runtime | CPU | async | 1 | 0.3115 | 0.4203 | 0.3426 | 0.1092 | 0.3422 | 0.4747 | 70.2283 | 14.2046 |
| ONNX Runtime | CPU | async | 2 | 0.3115 | 0.4203 | 0.3426 | 0.1092 | 0.3422 | 0.4747 | 101.7880 | 19.5992 |
| ONNX Runtime | CPU | async | 4 | 0.3115 | 0.4203 | 0.3426 | 0.1092 | 0.3422 | 0.4747 | 185.6340 | 21.4999 |
| ONNX Runtime | CPU | async | 8 | 0.3115 | 0.4203 | 0.3426 | 0.1092 | 0.3422 | 0.4747 | 407.2571 | 19.4830 |
| ONNX Runtime | CUDA | sync | 1 | 0.3115 | 0.4203 | 0.3426 | 0.1092 | 0.3422 | 0.4747 | 13.5386 | 73.7902 |
| ONNX Runtime | CUDA | async | 1 | 0.3115 | 0.4203 | 0.3426 | 0.1092 | 0.3422 | 0.4747 | 14.1857 | 69.7385 |
| ONNX Runtime | CUDA | async | 2 | 0.3115 | 0.4203 | 0.3426 | 0.1092 | 0.3422 | 0.4747 | 20.0909 | 98.5957 |
| ONNX Runtime | CUDA | async | 4 | 0.3115 | 0.4203 | 0.3426 | 0.1092 | 0.3422 | 0.4747 | 42.1931 | 94.3390 |
| ONNX Runtime | CUDA | async | 8 | 0.3115 | 0.4203 | 0.3426 | 0.1092 | 0.3422 | 0.4747 | 83.4153 | 95.6054 |
| TensorRT | CUDA | sync | 1 | 0.3115 | 0.4203 | 0.3426 | 0.1092 | 0.3422 | 0.4747 | 12.0644 | 82.8112 |
| TensorRT | CUDA | async | 1 | 0.3115 | 0.4203 | 0.3426 | 0.1092 | 0.3422 | 0.4747 | 11.9713 | 82.4827 |
| TensorRT | CUDA | async | 2 | 0.3115 | 0.4203 | 0.3426 | 0.1092 | 0.3422 | 0.4747 | 16.8240 | 117.3116 |
| TensorRT | CUDA | async | 4 | 0.3115 | 0.4203 | 0.3426 | 0.1092 | 0.3422 | 0.4747 | 29.5707 | 132.9852 |
| TensorRT | CUDA | async | 8 | 0.3115 | 0.4203 | 0.3426 | 0.1092 | 0.3422 | 0.4747 | 62.3157 | 126.8853 |

## Relationship To Smoke Results

The earlier [100-image validation summary](yolov8n-validation-results.md) remains useful as
an engineering smoke test for dependency availability and accuracy stability. It should not be
mixed into this results table or cited as final COCO performance.

This page is based on the full 5,000-image COCO val2017 split and supersedes the smoke run for
publishable `YOLOv8n` benchmark claims.
