#!/usr/bin/env python3

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO


BACKENDS = {
    "pytorch_fp32": "yolo11n.pt",
    "onnx_cuda_fp32": "models/yolo11n_fp32.onnx",
    "tensorrt_fp16": "models/yolo11n_fp16.engine",
}


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def load_frames(video_path: Path, limit: int):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    frames = []

    while len(frames) < limit:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)

    capture.release()

    if not frames:
        raise RuntimeError("No frames were decoded.")

    return frames


def percentile(values, percentage):
    return float(np.percentile(np.asarray(values), percentage))


def benchmark_backend(name, model_path, frames, warmup):
    print(f"\nLoading {name}: {model_path}", flush=True)

    model = YOLO(model_path, task="detect")

    warmup_frame = frames[0]

    for _ in range(warmup):
        model.predict(
            warmup_frame,
            imgsz=640,
            rect=False,
            conf=0.25,
            iou=0.50,
            device=0,
            verbose=False,
        )

    synchronize()

    latencies_ms = []
    detection_counts = []

    for index, frame in enumerate(frames, start=1):
        synchronize()
        started = time.perf_counter()

        result = model.predict(
            frame,
            imgsz=640,
            rect=False,
            conf=0.25,
            iou=0.50,
            device=0,
            verbose=False,
        )[0]

        synchronize()
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        latencies_ms.append(elapsed_ms)
        detection_counts.append(len(result.boxes))

        if index % 50 == 0 or index == len(frames):
            print(
                f"{name}: {index}/{len(frames)} frames",
                flush=True,
            )

    total_seconds = sum(latencies_ms) / 1000.0

    return {
        "backend": name,
        "model": model_path,
        "frames": len(frames),
        "warmup_iterations": warmup,
        "mean_latency_ms": statistics.fmean(latencies_ms),
        "median_latency_ms": statistics.median(latencies_ms),
        "p95_latency_ms": percentile(latencies_ms, 95),
        "p99_latency_ms": percentile(latencies_ms, 99),
        "throughput_fps": len(frames) / total_seconds,
        "mean_detections_per_frame": statistics.fmean(detection_counts),
        "frames_with_detections": sum(
            count > 0 for count in detection_counts
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--video",
        type=Path,
        default=Path("data/videos/red-panda.mp4"),
    )
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/backend_benchmark"),
    )
    args = parser.parse_args()

    if args.frames <= 0:
        raise ValueError("--frames must be positive")

    if args.warmup < 0:
        raise ValueError("--warmup cannot be negative")

    for path in BACKENDS.values():
        if not Path(path).is_file():
            raise FileNotFoundError(path)

    args.output.mkdir(parents=True, exist_ok=True)

    frames = load_frames(args.video, args.frames)

    print("Video:", args.video)
    print("Decoded benchmark frames:", len(frames))
    print("Warm-up iterations per backend:", args.warmup)
    print("GPU:", torch.cuda.get_device_name(0))

    results = []

    for name, model_path in BACKENDS.items():
        results.append(
            benchmark_backend(
                name,
                model_path,
                frames,
                args.warmup,
            )
        )

    baseline = results[0]["mean_latency_ms"]

    for result in results:
        result["speedup_vs_pytorch"] = (
            baseline / result["mean_latency_ms"]
        )

    json_path = args.output / "summary.json"
    csv_path = args.output / "summary.csv"

    json_path.write_text(
        json.dumps(
            {
                "video": str(args.video),
                "gpu": torch.cuda.get_device_name(0),
                "results": results,
            },
            indent=2,
        )
    )

    with csv_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )
        writer.writeheader()
        writer.writerows(results)

    print("\nBackend benchmark")
    print(
        f"{'Backend':<20}"
        f"{'Mean ms':>12}"
        f"{'P95 ms':>12}"
        f"{'P99 ms':>12}"
        f"{'FPS':>12}"
        f"{'Speedup':>12}"
    )

    for result in results:
        print(
            f"{result['backend']:<20}"
            f"{result['mean_latency_ms']:>12.3f}"
            f"{result['p95_latency_ms']:>12.3f}"
            f"{result['p99_latency_ms']:>12.3f}"
            f"{result['throughput_fps']:>12.2f}"
            f"{result['speedup_vs_pytorch']:>11.2f}x"
        )

    print("\nSaved:", json_path)
    print("Saved:", csv_path)


if __name__ == "__main__":
    main()
