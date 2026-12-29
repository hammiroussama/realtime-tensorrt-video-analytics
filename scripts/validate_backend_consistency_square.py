#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


MODELS = {
    "pytorch_fp32": "yolo11n.pt",
    "onnx_cuda_fp32": "models/yolo11n_fp32.onnx",
    "tensorrt_fp16": "models/yolo11n_fp16.engine",
}


def box_iou(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)

    area_a = max(0.0, box_a[2] - box_a[0]) * max(
        0.0, box_a[3] - box_a[1]
    )
    area_b = max(0.0, box_b[2] - box_b[0]) * max(
        0.0, box_b[3] - box_b[1]
    )

    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def extract_detections(result):
    boxes = result.boxes

    if boxes is None or len(boxes) == 0:
        return []

    xyxy = boxes.xyxy.cpu().numpy()
    classes = boxes.cls.cpu().numpy().astype(int)
    confidence = boxes.conf.cpu().numpy()

    return [
        {
            "box": box.astype(float),
            "class": int(class_id),
            "confidence": float(score),
        }
        for box, class_id, score in zip(
            xyxy,
            classes,
            confidence,
        )
    ]


def match_detections(reference, candidate, threshold=0.50):
    candidates_used = set()
    matched_ious = []

    for reference_detection in reference:
        best_index = None
        best_iou = 0.0

        for index, candidate_detection in enumerate(candidate):
            if index in candidates_used:
                continue

            if (
                candidate_detection["class"]
                != reference_detection["class"]
            ):
                continue

            iou = box_iou(
                reference_detection["box"],
                candidate_detection["box"],
            )

            if iou > best_iou:
                best_iou = iou
                best_index = index

        if best_index is not None and best_iou >= threshold:
            candidates_used.add(best_index)
            matched_ious.append(best_iou)

    return matched_ious


def load_frames(path, limit):
    capture = cv2.VideoCapture(str(path))

    if not capture.isOpened():
        raise RuntimeError(f"Could not open {path}")

    frames = []

    while len(frames) < limit:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)

    capture.release()
    return frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--video",
        type=Path,
        default=Path("data/videos/red-panda.mp4"),
    )
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "reports/backend_consistency/summary.json"
        ),
    )
    args = parser.parse_args()

    frames = load_frames(args.video, args.frames)
    models = {
        name: YOLO(path, task="detect")
        for name, path in MODELS.items()
    }

    predictions = {}

    for name, model in models.items():
        backend_predictions = []

        for index, frame in enumerate(frames, start=1):
            result = model.predict(
                frame,
                imgsz=640,
                rect=False,
                conf=0.25,
                iou=0.50,
                device=0,
                verbose=False,
            )[0]

            backend_predictions.append(
                extract_detections(result)
            )

            if index % 50 == 0 or index == len(frames):
                print(
                    f"{name}: {index}/{len(frames)}",
                    flush=True,
                )

        predictions[name] = backend_predictions

    reference_name = "pytorch_fp32"
    reference_predictions = predictions[reference_name]
    comparisons = []

    for name in ("onnx_cuda_fp32", "tensorrt_fp16"):
        total_reference = 0
        total_candidate = 0
        total_matches = 0
        all_matched_ious = []
        equal_count_frames = 0

        for reference, candidate in zip(
            reference_predictions,
            predictions[name],
        ):
            matches = match_detections(
                reference,
                candidate,
                threshold=0.50,
            )

            total_reference += len(reference)
            total_candidate += len(candidate)
            total_matches += len(matches)
            all_matched_ious.extend(matches)

            if len(reference) == len(candidate):
                equal_count_frames += 1

        precision = (
            total_matches / total_candidate
            if total_candidate
            else 0.0
        )
        recall = (
            total_matches / total_reference
            if total_reference
            else 0.0
        )

        comparisons.append(
            {
                "reference": reference_name,
                "candidate": name,
                "frames": len(frames),
                "reference_detections": total_reference,
                "candidate_detections": total_candidate,
                "matched_detections_iou_0_5": total_matches,
                "precision_against_reference": precision,
                "recall_against_reference": recall,
                "mean_matched_iou": (
                    float(np.mean(all_matched_ious))
                    if all_matched_ious
                    else 0.0
                ),
                "equal_detection_count_frames": (
                    equal_count_frames
                ),
                "equal_detection_count_fraction": (
                    equal_count_frames / len(frames)
                ),
            }
        )

    output = {
        "video": str(args.video),
        "frames": len(frames),
        "iou_match_threshold": 0.50,
        "comparisons": comparisons,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2))

    for comparison in comparisons:
        print()
        print("Candidate:", comparison["candidate"])
        print(
            "Precision:",
            f"{comparison['precision_against_reference']:.4f}",
        )
        print(
            "Recall:",
            f"{comparison['recall_against_reference']:.4f}",
        )
        print(
            "Mean matched IoU:",
            f"{comparison['mean_matched_iou']:.4f}",
        )
        print(
            "Equal-count frames:",
            f"{comparison['equal_detection_count_frames']}"
            f"/{comparison['frames']}",
        )

    print("\nSaved:", args.output)


if __name__ == "__main__":
    main()
