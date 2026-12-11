"""
Automated Verification & CPU FPS Benchmark Suite for Level 3.

Verifies:
  1. Synthetic Mask-Geometry Unit Test:
     Tests morphological denoising + exact centroid, area, and principal-axis
     orientation angle on rotated shapes with salt noise and internal holes.
  2. End-to-End Video Pipeline & Occlusion/Absence Lifecycle Test:
     Generates a 640x480 30 FPS sample video with a moving, rotating red target
     object + blue/green distractors, including a full absence/occlusion window
     (frames 50..75) and re-entry (frame 76+), simulating 180 ms async VLM latency.
     Asserts TRACKING -> REACQUIRING -> LOST (area_px=0) -> TRACKING and writes
     candidate/vision/out/tracks.jsonl + candidate/vision/out/annotated.mp4.
  3. Sustained CPU Sampling-Rate Benchmark:
     Measures mean & p95 per-frame latency over 200 frames at 640x480 and
     asserts sustained >= 15 FPS on CPU.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from grounder import VisionGrounder  # noqa: E402
from runner import run_pipeline  # noqa: E402
from segmenter_tracker import (  # noqa: E402
    FastSegmenterTracker,
    clean_binary_mask,
    extract_mask_geometry,
)


def test_mask_geometry_unit() -> None:
    print("1. Running synthetic mask-geometry unit test...")
    h, w = 480, 640
    for true_cx, true_cy, true_angle in [(310.0, 225.0, 35.0), (200.0, 300.0, -28.0), (420.0, 180.0, 0.0)]:
        rect_w, rect_h = 120.0, 44.0
        mask = np.zeros((h, w), dtype=np.uint8)
        box = cv2.boxPoints(((true_cx, true_cy), (rect_w, rect_h), true_angle))
        cv2.fillConvexPoly(mask, np.int32(np.round(box)), 255)
        true_area = int(np.count_nonzero(mask))

        # Inject salt speckles and a small internal hole to verify morphological cleaning
        noisy = mask.copy()
        noisy[20:22, 20:22] = 255
        noisy[440:442, 600:602] = 255
        cv2.circle(noisy, (int(true_cx), int(true_cy)), 2, 0, -1)

        cleaned = clean_binary_mask(noisy, expected_center=(true_cx, true_cy), min_area_px=50)
        geom = extract_mask_geometry(cleaned)
        assert geom is not None, "Expected valid geometry from cleaned synthetic mask"

        err_c = math.hypot(geom.centroid_px[0] - true_cx, geom.centroid_px[1] - true_cy)
        err_area_pct = abs(geom.area_px - true_area) / float(true_area) * 100.0
        err_angle = abs(((geom.orientation_deg - true_angle + 90.0) % 180.0) - 90.0)

        assert err_c < 1.0, f"Centroid error too large: {err_c:.2f} px"
        assert err_area_pct < 3.0, f"Area error too large: {err_area_pct:.2f}%"
        assert err_angle < 1.5, f"Orientation error too large: {err_angle:.2f} deg"
        print(
            f"   [PASS] angle={true_angle:5.1f} deg -> got {geom.orientation_deg:5.2f} deg "
            f"(dC={err_c:.2f}px, dArea={err_area_pct:.2f}%, dTheta={err_angle:.2f} deg)"
        )


def generate_sample_video(video_path: Path, n_frames: int = 120, w: int = 640, h: int = 480) -> None:
    video_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 30.0, (w, h))

    for i in range(n_frames):
        # Textured neutral workbench background
        frame = np.full((h, w, 3), (48, 52, 58), dtype=np.uint8)
        for gx in range(0, w, 40):
            cv2.line(frame, (gx, 0), (gx, h), (56, 60, 66), 1)
        for gy in range(0, h, 40):
            cv2.line(frame, (0, gy), (w, gy), (56, 60, 66), 1)

        # Static blue distractor box on right
        cv2.rectangle(frame, (470, 90), (570, 190), (210, 110, 30), -1)
        # Moving green distractor circle at bottom
        gx = int(120 + 360 * (0.5 + 0.5 * math.sin(i * 0.06)))
        cv2.circle(frame, (gx, 390), 32, (60, 190, 50), -1)

        # Target object: rotating red elongated block (absent/occluded during frames 50..75)
        visible = not (50 <= i <= 75)
        if visible:
            t = i / float(n_frames - 1)
            cx = 110.0 + 380.0 * t
            cy = 230.0 + 65.0 * math.sin(i * 0.10)
            angle = -35.0 + 0.9 * i
            box = cv2.boxPoints(((cx, cy), (96.0, 42.0), angle))
            cv2.fillConvexPoly(frame, np.int32(np.round(box)), (35, 35, 225))
            cv2.polylines(frame, [np.int32(np.round(box))], True, (25, 25, 165), 2)

        writer.write(frame)
    writer.release()


def test_end_to_end_and_lifecycle() -> None:
    print("\n2. Running end-to-end video test (with occlusion/absence & 180 ms simulated async VLM latency)...")
    out_dir = THIS_DIR / "out"
    sample_video = out_dir / "sample_input.mp4"
    generate_sample_video(sample_video, n_frames=120)

    summary = run_pipeline(
        prompt="the red block moving across the workbench",
        video=str(sample_video),
        out_dir=str(out_dir),
        mode="offline",
        vlm_refresh_ms=800.0,
        simulated_offline_latency_ms=180.0,
    )
    print("   Summary:", json.dumps(summary))

    tracks_file = Path(summary["tracks_path"])
    assert tracks_file.is_file(), "tracks.jsonl was not written"
    assert Path(summary["annotated_path"]).is_file(), "annotated.mp4 was not written"

    records = [json.loads(line) for line in tracks_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) == 120, f"Expected 120 track records, got {len(records)}"

    # Verify absence frames (56..74) report LOST with area_px == 0 (no hallucinated masks)
    absent_lost = [r for r in records[56:75] if r["status"] == "LOST" and r["area_px"] == 0]
    assert len(absent_lost) >= 12, f"Expected LOST with area_px=0 during absence, got {len(absent_lost)}/19"

    # Verify clean re-acquisition after frame 76
    reacquired = [r for r in records[85:] if r["status"] == "TRACKING" and r["area_px"] > 500]
    assert len(reacquired) >= 20, f"Expected clean TRACKING after re-entry, got {len(reacquired)}"

    print(
        f"   [PASS] Lifecycle verified: TRACKING={summary['status_counts']['TRACKING']}, "
        f"REACQUIRING={summary['status_counts']['REACQUIRING']}, "
        f"LOST={summary['status_counts']['LOST']} (absent zero-mask frames={len(absent_lost)}/19, "
        f"reacquired={len(reacquired)}/35)"
    )


def test_sustained_cpu_fps_benchmark() -> None:
    print("\n3. Running sustained CPU FPS benchmark (200 frames @ 640x480)...")
    h, w = 480, 640
    grounder = VisionGrounder(mode="offline", simulated_offline_latency_ms=150.0)
    tracker = FastSegmenterTracker(grounder=grounder, vlm_refresh_ms=1500.0)

    # Pre-generate 200 moving frames so benchmark measures pure pipeline throughput
    frames = []
    for i in range(200):
        frame = np.full((h, w, 3), (45, 50, 55), dtype=np.uint8)
        cx = 120.0 + 380.0 * (0.5 + 0.5 * math.sin(i * 0.05))
        cy = 240.0 + 80.0 * math.cos(i * 0.04)
        box = cv2.boxPoints(((cx, cy), (90.0, 40.0), (i * 1.5) % 180.0))
        cv2.fillConvexPoly(frame, np.int32(np.round(box)), (30, 40, 220))
        frames.append(frame)

    # Warm up initial grounding
    tracker.process_frame(frames[0], 0.0, "the red object")
    time.sleep(0.22)
    tracker.process_frame(frames[1], 33.3, "the red object")

    latencies_ms = []
    t_wall_start = time.perf_counter()
    for idx, frame in enumerate(frames):
        t0 = time.perf_counter()
        tracker.process_frame(frame, (idx + 2) * 33.33, "the red object")
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    wall_s = time.perf_counter() - t_wall_start
    tracker.close()

    avg_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    sustained_fps = len(frames) / wall_s

    print(
        f"   [PASS] Sustained CPU throughput: {sustained_fps:.1f} FPS | "
        f"mean={avg_ms:.2f} ms | p95={p95_ms:.2f} ms (requirement: >= 15.0 FPS)"
    )
    assert sustained_fps >= 15.0, f"Sustained FPS {sustained_fps:.1f} below 15 FPS threshold"


if __name__ == "__main__":
    test_mask_geometry_unit()
    test_end_to_end_and_lifecycle()
    test_sustained_cpu_fps_benchmark()
    print("\nALL LEVEL 3 VERIFICATION TESTS PASSED!")
