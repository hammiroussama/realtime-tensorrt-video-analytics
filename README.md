# Real-Time Multi-Object Tracking with TensorRT-Optimized Inference

This project studies the complete path from a PyTorch object detector to a measured real-time video analytics system. The final implementation will combine object detection, multi-object tracking, ONNX/TensorRT deployment, and a C++ inference application. Every optimization will be evaluated against the same held-out videos so speed improvements are reported together with their accuracy cost.

## Planned system

```text
video / camera / RTSP
        |
decode and resize
        |
object detector: PyTorch -> ONNX -> TensorRT FP16 / INT8
        |
ByteTrack association
        |
tracked objects, annotated video, and structured events
```

## What will be measured

- detection mAP and tracking HOTA, IDF1, and MOTA when labels are available;
- end-to-end FPS and p50/p95 latency;
- decode, preprocessing, inference, tracking, and rendering time;
- peak GPU memory and model size;
- FP32, FP16, and INT8 accuracy-performance trade-offs;
- Python versus C++ runtime performance.

## Repository layout

```text
configs/       experiment and benchmark settings
cpp/           C++ inference application and CMake build
scripts/       environment, dataset, export, and benchmark entry points
src/           reusable Python pipeline components
tests/         deterministic unit tests
artifacts/     generated metrics and engines, excluded from Git
runs/          logs and rendered videos, excluded from Git
```

## First milestone

The first milestone audits the server before selecting a detector or dataset:

```bash
python scripts/audit_environment.py --output artifacts/environment_audit.json

python scripts/find_video_data.py \
  --roots /data/Amine/oussama/projects /data/Amine/datasets \
  --output artifacts/video_inventory.json

python -m unittest discover -s tests -v
```

This avoids assuming that TensorRT, a tracking dataset, or an available GPU already exists. Training and benchmarking begin only after the audit is reviewed.

## Evaluation rules

1. Dataset splits are fixed before optimization begins.
2. PyTorch, ONNX Runtime, and TensorRT use identical preprocessing and postprocessing.
3. Warm-up runs are excluded from latency statistics.
4. GPU timing uses synchronization around the measured region.
5. End-to-end FPS includes video decode and tracking; model-only latency is reported separately.
6. The same confidence, NMS, and tracking thresholds are used unless an experiment explicitly studies them.
7. TensorRT speedups are accompanied by accuracy deltas against the PyTorch reference.

## Status

Repository scaffold and audit tooling are ready. No benchmark results are claimed yet.

<!-- validated-square-results:start -->
## Benchmark results

I built this project to see how much latency TensorRT could save in a video
tracking pipeline and how closely the exported detector would match PyTorch.

![YOLO11n detection latency and throughput on an RTX 4090](docs/images/backend_benchmark_square.png)

I ran YOLO11n on the same 300 predecoded frames on an RTX 4090. All three
backends used 640 × 640 inputs, batch size 1, and 20 warm-up iterations.

| Backend | Mean latency | P95 latency | Detection throughput | Speedup |
|:--|--:|--:|--:|--:|
| PyTorch FP32 | 7.95 ms | 8.34 ms | 125.8 FPS | 1.00× |
| ONNX Runtime CUDA FP32 | 4.51 ms | 4.72 ms | 221.9 FPS | 1.76× |
| TensorRT FP16 | **1.92 ms** | **2.02 ms** | **519.7 FPS** | **4.13×** |

The timer covers the detection call, including preprocessing and postprocessing
on already decoded frames. Video decoding, ByteTrack, and output encoding are
outside this measurement.

I also compared boxes by class at an IoU threshold of 0.50. ONNX matched
648 of 649 PyTorch detections, with a mean matched IoU of 0.9993. TensorRT
matched 642 of 649, with a mean matched IoU of 0.9974. These figures measure
agreement with PyTorch on this clip. Ground-truth accuracy was not measured.

For the tracking demo, I ran TensorRT with ByteTrack on the full 895-frame clip.
The saved video decoded through the final frame, and 1,299 of 1,309 detection
rows included a track ID.
<!-- validated-square-results:end -->
