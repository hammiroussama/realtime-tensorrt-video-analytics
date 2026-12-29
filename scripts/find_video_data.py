#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
LABEL_NAMES = {"labels", "annotations", "gt", "groundtruth", "ground_truth"}


def inspect_roots(roots: list[Path], max_files: int) -> dict[str, object]:
    videos: list[dict[str, object]] = []
    label_directories: list[str] = []
    visited = 0
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            visited += 1
            if visited > max_files:
                return {
                    "roots": [str(item) for item in roots],
                    "scan_truncated": True,
                    "visited_paths": visited,
                    "video_count": len(videos),
                    "videos": videos,
                    "extensions": dict(Counter(item["suffix"] for item in videos)),
                    "possible_label_directories": sorted(set(label_directories)),
                }
            if path.is_dir() and path.name.lower() in LABEL_NAMES:
                label_directories.append(str(path))
            elif path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES:
                videos.append({
                    "path": str(path),
                    "suffix": path.suffix.lower(),
                    "size_bytes": path.stat().st_size,
                })
    return {
        "roots": [str(item) for item in roots],
        "scan_truncated": False,
        "visited_paths": visited,
        "video_count": len(videos),
        "videos": videos,
        "extensions": dict(Counter(item["suffix"] for item in videos)),
        "possible_label_directories": sorted(set(label_directories)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Find existing videos and possible tracking labels.")
    parser.add_argument("--roots", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-files", type=int, default=250_000)
    args = parser.parse_args()
    report = inspect_roots(args.roots, args.max_files)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
