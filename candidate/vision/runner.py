"""
Unified CLI and API entry point for Level 3 — Live Prompt-Driven Object
Segmentation & Localization.

Supports both:
  - Complete video file:  --video path/to/video.mp4
  - Live frame stream:    --live 0   (webcam index)
                          --live path/to/frame_dir/   (sequential image stream)
                          --live rtsp://... or http://...   (network stream)

Both modes route every frame through the exact same
`FastSegmenterTracker.process_frame(frame, timestamp_ms, description)` API.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from grounder import VisionGrounder  # noqa: E402
from segmenter_tracker import FastSegmenterTracker, render_overlay  # noqa: E402


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _resize_if_needed(frame: np.ndarray, max_width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if max_width > 0 and w > max_width:
        scale = max_width / float(w)
        return cv2.resize(frame, (max_width, int(round(h * scale))))
    return frame


def iter_video_frames(
    video_path: str, max_width: int = 640
) -> Tuple[Iterator[Tuple[np.ndarray, float]], float]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video file: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    def _gen() -> Iterator[Tuple[np.ndarray, float]]:
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                ts_ms = (idx * 1000.0) / fps
                yield _resize_if_needed(frame, max_width), ts_ms
                idx += 1
        finally:
            cap.release()

    return _gen(), float(fps)


def iter_live_frames(
    source: str, max_width: int = 640, max_frames: int = 0
) -> Tuple[Iterator[Tuple[np.ndarray, float]], float]:
    p = Path(source)
    if p.is_dir():
        files = sorted([f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS])
        if not files:
            raise RuntimeError(f"No image frames found in directory: {source}")

        def _dir_gen() -> Iterator[Tuple[np.ndarray, float]]:
            t_start = time.perf_counter()
            for idx, fp in enumerate(files):
                if max_frames > 0 and idx >= max_frames:
                    break
                frame = cv2.imread(str(fp))
                if frame is None:
                    continue
                ts_ms = (time.perf_counter() - t_start) * 1000.0
                yield _resize_if_needed(frame, max_width), ts_ms

        return _dir_gen(), 30.0

    cam_target: object = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cam_target)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open live source: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    def _cam_gen() -> Iterator[Tuple[np.ndarray, float]]:
        t_start = time.perf_counter()
        idx = 0
        try:
            while True:
                if max_frames > 0 and idx >= max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                ts_ms = (time.perf_counter() - t_start) * 1000.0
                yield _resize_if_needed(frame, max_width), ts_ms
                idx += 1
        finally:
            cap.release()

    return _cam_gen(), float(fps)


def run_pipeline(
    prompt: str,
    video: Optional[str] = None,
    live: Optional[str] = None,
    out_dir: str = str(THIS_DIR / "out"),
    mode: str = "auto",
    mock_json: Optional[str] = None,
    max_width: int = 640,
    max_frames: int = 0,
    vlm_refresh_ms: float = 1500.0,
    display: bool = False,
    simulated_offline_latency_ms: float = 0.0,
) -> dict:
    if bool(video) == bool(live):
        raise ValueError("Specify exactly one of --video <file> or --live <camera|frame_dir|stream>.")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tracks_path = out_path / "tracks.jsonl"
    video_out_path = out_path / "annotated.mp4"

    grounder = VisionGrounder(
        mode=mode,
        mock_json=mock_json,
        simulated_offline_latency_ms=simulated_offline_latency_ms,
    )
    tracker = FastSegmenterTracker(
        grounder=grounder,
        vlm_refresh_ms=vlm_refresh_ms,
        sync_initial_grounding=bool(video),
    )

    frame_iter, out_fps = (
        iter_video_frames(video, max_width=max_width)
        if video
        else iter_live_frames(live or "0", max_width=max_width, max_frames=max_frames)
    )

    writer: Optional[cv2.VideoWriter] = None
    proc_times_ms = []
    status_counts = {"TRACKING": 0, "REACQUIRING": 0, "LOST": 0}
    total_frames = 0

    try:
        with tracks_path.open("w", encoding="utf-8") as jf:
            for frame, ts_ms in frame_iter:
                if max_frames > 0 and total_frames >= max_frames:
                    break

                record, mask = tracker.process_frame(frame, ts_ms, prompt)
                proc_times_ms.append(record["proc_ms"])
                status_counts[record["status"]] = status_counts.get(record["status"], 0) + 1
                jf.write(json.dumps(record) + "\n")

                vis = render_overlay(frame, mask, record, prompt)
                if writer is None:
                    h, w = vis.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(video_out_path), fourcc, max(10.0, min(out_fps, 60.0)), (w, h))
                writer.write(vis)

                if display:
                    cv2.imshow("PROJECT ATLAS - Level 3 Live Segmentation", vis)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break

                total_frames += 1
    except KeyboardInterrupt:
        print("\nInterrupted by user; finalizing outputs...", flush=True)
    finally:
        tracker.close()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()

    avg_ms = float(np.mean(proc_times_ms)) if proc_times_ms else 0.0
    p95_ms = float(np.percentile(proc_times_ms, 95)) if proc_times_ms else 0.0
    avg_fps = (1000.0 / avg_ms) if avg_ms > 0 else 0.0

    return {
        "mode": grounder.mode,
        "prompt": prompt,
        "frames": total_frames,
        "avg_ms": round(avg_ms, 2),
        "p95_ms": round(p95_ms, 2),
        "avg_fps": round(avg_fps, 1),
        "status_counts": status_counts,
        "tracks_path": str(tracks_path),
        "annotated_path": str(video_out_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="PROJECT ATLAS Level 3 — Live Prompt-Driven Object Segmentation")
    parser.add_argument("--prompt", required=True, help="Plain-English target object description")
    parser.add_argument("--video", default=None, help="Input video file path (.mp4, .mov, .avi)")
    parser.add_argument("--live", default=None, help="Live source: webcam index (0), frame directory, or stream URL")
    parser.add_argument("--mode", choices=["auto", "live", "offline"], default="auto", help="Grounding mode")
    parser.add_argument("--mock-json", default=None, help="Optional mock VLM JSON string or path for offline testing")
    parser.add_argument("--out-dir", default=str(THIS_DIR / "out"), help="Output directory for tracks.jsonl & annotated.mp4")
    parser.add_argument("--max-width", type=int, default=640, help="Working resolution width cap")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional frame cap (0 = all frames)")
    parser.add_argument("--vlm-refresh-ms", type=float, default=5000.0, help="Periodic async VLM refresh interval (ms)")
    parser.add_argument("--display", action="store_true", help="Show live preview window (press q to quit)")
    args = parser.parse_args()

    summary = run_pipeline(
        prompt=args.prompt,
        video=args.video,
        live=args.live,
        out_dir=args.out_dir,
        mode=args.mode,
        mock_json=args.mock_json,
        max_width=args.max_width,
        max_frames=args.max_frames,
        vlm_refresh_ms=args.vlm_refresh_ms,
        display=args.display,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
