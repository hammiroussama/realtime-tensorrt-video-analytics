#!/usr/bin/env python3

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


input_path = Path("reports/backend_benchmark/summary.json")
output_path = Path("reports/backend_benchmark/benchmark_results.png")

data = json.loads(input_path.read_text())
results = data["results"]

labels = ["PyTorch\nFP32", "ONNX CUDA\nFP32", "TensorRT\nFP16"]
mean_latency = [item["mean_latency_ms"] for item in results]
p95_latency = [item["p95_latency_ms"] for item in results]
throughput = [item["throughput_fps"] for item in results]
speedup = [item["speedup_vs_pytorch"] for item in results]

colors = ["#4C78A8", "#2A9D8F", "#E76F51"]
x = np.arange(len(labels))
width = 0.34

fig, axes = plt.subplots(1, 2, figsize=(13, 5.3))

axes[0].bar(
    x - width / 2,
    mean_latency,
    width,
    label="Mean",
    color=colors,
)
axes[0].bar(
    x + width / 2,
    p95_latency,
    width,
    label="P95",
    color=colors,
    alpha=0.55,
)

axes[0].set_title("End-to-end latency")
axes[0].set_ylabel("Latency per frame (ms)")
axes[0].set_xticks(x, labels)
axes[0].legend()
axes[0].grid(axis="y", alpha=0.25)

for index, value in enumerate(mean_latency):
    axes[0].text(
        index - width / 2,
        value + 0.15,
        f"{value:.2f}",
        ha="center",
        fontsize=9,
    )

bars = axes[1].bar(
    x,
    throughput,
    color=colors,
)

axes[1].set_title("Single-stream throughput")
axes[1].set_ylabel("Frames per second")
axes[1].set_xticks(x, labels)
axes[1].grid(axis="y", alpha=0.25)

for index, (bar, fps, gain) in enumerate(
    zip(bars, throughput, speedup)
):
    axes[1].text(
        bar.get_x() + bar.get_width() / 2,
        fps + 10,
        f"{fps:.1f} FPS\n{gain:.2f}×",
        ha="center",
        fontsize=9,
    )

fig.suptitle(
    "YOLO11n backend benchmark on NVIDIA GeForce RTX 4090",
    fontsize=15,
    fontweight="bold",
)

fig.text(
    0.5,
    0.01,
    "300 video frames · 20 warm-up iterations · "
    "640 px input · batch size 1",
    ha="center",
    fontsize=9,
)

fig.tight_layout(rect=(0, 0.05, 1, 0.92))
output_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output_path, dpi=200, bbox_inches="tight")

print("Saved:", output_path)
