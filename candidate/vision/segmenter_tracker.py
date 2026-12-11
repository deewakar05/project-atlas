"""
High-FPS local object segmentation, mask propagation, morphological cleaning,
and spatial geometry extraction for Level 3.

Core design:
  - Decouples slow semantic grounding (AsyncGrounderWorker) from a fast CPU-only
    local segmentation loop (>= 30–100 FPS at 640x480).
  - Learns a foreground-vs-background appearance model (HSV 2D histogram +
    CIELAB contrast model) from each VLM grounding box.
  - Propagates a pixel-level binary segmentation mask inside a motion-predicted
    ROI, cleans it with morphological open/close + connected-component scoring,
    and extracts centroid, tight bbox, oriented bbox / principal-axis angle,
    area, and velocity directly from the binary mask.
  - Rejects impossible teleports/noise spikes and reports LOST (area_px=0)
    without hallucinating masks when the target leaves or is occluded.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from grounder import AsyncGrounderWorker, GroundingResult, VisionGrounder


@dataclass
class MaskGeometry:
    area_px: int
    area_pct: float
    centroid_px: Tuple[float, float]
    centroid_norm: Tuple[float, float]
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    orientation_deg: float
    obb_points: List[List[int]]


def clean_binary_mask(
    raw_mask: np.ndarray,
    expected_center: Optional[Tuple[float, float]] = None,
    expected_area: Optional[float] = None,
    min_area_px: int = 80,
) -> np.ndarray:
    """Morphologically denoise a raw binary mask and select the best connected component."""
    if raw_mask is None or raw_mask.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)

    binary = (raw_mask > 0).astype(np.uint8) * 255
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k_close)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(binary)

    h, w = binary.shape[:2]
    diag = max(1.0, math.hypot(w, h))
    best_idx = -1
    best_score = -1e9

    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue
        cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
        score = math.log1p(area)

        if expected_center is not None:
            dist_norm = math.hypot(cx - expected_center[0], cy - expected_center[1]) / diag
            score -= 4.0 * dist_norm

        if expected_area is not None and expected_area > 0:
            ratio = area / expected_area
            if ratio < 0.15 or ratio > 5.0:
                score -= 3.0
            else:
                score -= abs(math.log(max(ratio, 1e-4)))

        if score > best_score:
            best_score = score
            best_idx = idx

    if best_idx == -1:
        return np.zeros_like(binary)

    out = np.zeros_like(binary)
    out[labels == best_idx] = 255
    return out


def extract_mask_geometry(clean_mask: np.ndarray) -> Optional[MaskGeometry]:
    """Compute centroid, area, tight AABB, and principal-axis angle directly from binary mask."""
    h, w = clean_mask.shape[:2]
    m = cv2.moments(clean_mask, binaryImage=True)
    area_px = int(round(m["m00"]))
    if area_px <= 0:
        return None

    cx = float(m["m10"] / m["m00"])
    cy = float(m["m01"] / m["m00"])
    area_pct = (100.0 * area_px) / float(h * w)

    # Principal-axis orientation from central second moments
    mu20 = float(m["mu20"])
    mu02 = float(m["mu02"])
    mu11 = float(m["mu11"])
    angle_rad = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
    orientation_deg = math.degrees(angle_rad)

    x, y, bw, bh = cv2.boundingRect(clean_mask)

    contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    obb_points: List[List[int]] = []
    if contours:
        largest = max(contours, key=cv2.contourArea)
        rect = cv2.minAreaRect(largest)
        box = cv2.boxPoints(rect)
        obb_points = [[int(round(pt[0])), int(round(pt[1]))] for pt in box]

    return MaskGeometry(
        area_px=area_px,
        area_pct=area_pct,
        centroid_px=(cx, cy),
        centroid_norm=(cx / float(w), cy / float(h)),
        bbox=(int(x), int(y), int(bw), int(bh)),
        orientation_deg=orientation_deg,
        obb_points=obb_points,
    )


class AppearanceModel:
    """Fast foreground-vs-background HSV + CIELAB color likelihood model."""

    def __init__(self) -> None:
        self.fg_hist_hs: Optional[np.ndarray] = None
        self.bg_hist_hs: Optional[np.ndarray] = None
        self.fg_lab_mean: Optional[np.ndarray] = None
        self.fg_lab_std: Optional[np.ndarray] = None
        self.bg_lab_mean: Optional[np.ndarray] = None
        self.valid = False

    def fit(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> bool:
        h, w = frame.shape[:2]
        x, y, bw, bh = bbox
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(w, x + bw)
        y2 = min(h, y + bh)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return False

        # Inner core (central 60% of box) represents foreground; outer ring represents background
        pad_x = max(1, int(0.2 * (x2 - x1)))
        pad_y = max(1, int(0.2 * (y2 - y1)))
        cx1, cy1 = x1 + pad_x, y1 + pad_y
        cx2, cy2 = max(cx1 + 2, x2 - pad_x), max(cy1 + 2, y2 - pad_y)

        ring_pad = max(12, int(0.45 * max(bw, bh)))
        ox1 = max(0, x1 - ring_pad)
        oy1 = max(0, y1 - ring_pad)
        ox2 = min(w, x2 + ring_pad)
        oy2 = min(h, y2 + ring_pad)

        roi_bgr = frame[oy1:oy2, ox1:ox2]
        roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

        fg_mask = np.zeros(roi_bgr.shape[:2], dtype=np.uint8)
        fg_mask[cy1 - oy1 : cy2 - oy1, cx1 - ox1 : cx2 - ox1] = 255

        bg_mask = np.full(roi_bgr.shape[:2], 255, dtype=np.uint8)
        bg_mask[y1 - oy1 : y2 - oy1, x1 - ox1 : x2 - ox1] = 0

        fg_hist = cv2.calcHist([roi_hsv], [0, 1], fg_mask, [30, 32], [0, 180, 0, 256])
        cv2.normalize(fg_hist, fg_hist, 0, 1.0, cv2.NORM_MINMAX)

        bg_hist = cv2.calcHist([roi_hsv], [0, 1], bg_mask, [30, 32], [0, 180, 0, 256])
        cv2.normalize(bg_hist, bg_hist, 0, 1.0, cv2.NORM_MINMAX)

        fg_pixels = roi_lab[fg_mask > 0]
        bg_pixels = roi_lab[bg_mask > 0]
        if fg_pixels.size == 0:
            return False

        self.fg_hist_hs = fg_hist
        self.bg_hist_hs = bg_hist
        self.fg_lab_mean = np.mean(fg_pixels, axis=0)
        self.fg_lab_std = np.maximum(np.std(fg_pixels, axis=0), np.array([14.0, 10.0, 10.0], dtype=np.float32))
        self.bg_lab_mean = np.mean(bg_pixels, axis=0) if bg_pixels.size > 0 else np.array([128.0, 128.0, 128.0], dtype=np.float32)
        self.valid = True
        return True

    def segment_roi(
        self, frame: np.ndarray, roi_box: Tuple[int, int, int, int]
    ) -> Tuple[np.ndarray, float]:
        """Compute a foreground binary mask inside roi_box plus a [0,1] match confidence score."""
        h, w = frame.shape[:2]
        rx1, ry1, rx2, ry2 = roi_box
        rx1 = max(0, min(w - 1, rx1))
        ry1 = max(0, min(h - 1, ry1))
        rx2 = max(rx1 + 1, min(w, rx2))
        ry2 = max(ry1 + 1, min(h, ry2))

        crop = frame[ry1:ry2, rx1:rx2]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)

        # 1. Fast HS histogram log-likelihood ratio
        fg_bp = cv2.calcBackProject([hsv], [0, 1], self.fg_hist_hs, [0, 180, 0, 256], 1.0)
        bg_bp = cv2.calcBackProject([hsv], [0, 1], self.bg_hist_hs, [0, 180, 0, 256], 1.0)
        hist_score = fg_bp / (fg_bp + bg_bp + 0.08)

        # 2. CIELAB Mahalanobis proximity to learned foreground
        diff = (lab - self.fg_lab_mean) / (self.fg_lab_std * 1.35)
        dist_sq = 0.35 * (diff[:, :, 0] ** 2) + 1.0 * (diff[:, :, 1] ** 2) + 1.0 * (diff[:, :, 2] ** 2)
        lab_score = np.exp(-0.5 * dist_sq)

        prob = 0.55 * hist_score + 0.45 * lab_score
        local_mask = (prob >= 0.48).astype(np.uint8) * 255

        full_mask = np.zeros((h, w), dtype=np.uint8)
        full_mask[ry1:ry2, rx1:rx2] = local_mask

        fg_vals = prob[local_mask > 0]
        confidence = float(np.mean(fg_vals)) if fg_vals.size > 0 else 0.0
        return full_mask, confidence


class FastSegmenterTracker:
    """
    Core Level 3 pipeline exposing `process_frame(frame, timestamp_ms, description)`.
    Identical interface for both video-file and live-stream ingestion.
    """

    def __init__(
        self,
        grounder: Optional[VisionGrounder] = None,
        vlm_refresh_ms: float = 5000.0,
        vlm_cooldown_ms: float = 2500.0,
        min_area_px: int = 80,
        max_jump_frac: float = 0.28,
        lost_grace_frames: int = 4,
        sync_initial_grounding: bool = False,
    ) -> None:
        self.grounder = grounder or VisionGrounder(mode="auto")
        self.worker = AsyncGrounderWorker(self.grounder)
        self.appearance = AppearanceModel()

        self.vlm_refresh_ms = vlm_refresh_ms
        self.vlm_cooldown_ms = vlm_cooldown_ms
        self.min_area_px = min_area_px
        self.max_jump_frac = max_jump_frac
        self.lost_grace_frames = lost_grace_frames
        self.sync_initial_grounding = sync_initial_grounding

        self.frame_idx = 0
        self.status = "REACQUIRING"
        self.last_vlm_submit_ms = -1e9
        self.last_vlm_sync_ms: Optional[float] = None
        self.vlm_backoff_until_ms = -1e9
        self.vlm_error_streak = 0
        self.last_geom: Optional[MaskGeometry] = None
        self.last_ts_ms: Optional[float] = None
        self.velocity_px_s: Tuple[float, float] = (0.0, 0.0)
        self.missing_streak = 0
        self._last_mask: Optional[np.ndarray] = None

    def _predict_roi(self, frame_shape: Tuple[int, int], dt_s: float) -> Tuple[int, int, int, int]:
        h, w = frame_shape
        if self.last_geom is None:
            return (0, 0, w, h)
        x, y, bw, bh = self.last_geom.bbox
        vx, vy = self.velocity_px_s
        dx = vx * dt_s
        dy = vy * dt_s
        cx = x + bw * 0.5 + dx
        cy = y + bh * 0.5 + dy
        expand = 1.9 if self.status == "TRACKING" else 2.6
        half_w = max(48.0, bw * 0.5 * expand)
        half_h = max(48.0, bh * 0.5 * expand)
        return (
            int(max(0, cx - half_w)),
            int(max(0, cy - half_h)),
            int(min(w, cx + half_w)),
            int(min(h, cy + half_h)),
        )

    def _maybe_trigger_grounder(self, frame: np.ndarray, timestamp_ms: float, description: str) -> None:
        if timestamp_ms < self.vlm_backoff_until_ms:
            return
        since_submit = timestamp_ms - self.last_vlm_submit_ms
        if since_submit < self.vlm_cooldown_ms:
            return
        need_initial = self.last_vlm_sync_ms is None
        need_refresh = (timestamp_ms - (self.last_vlm_sync_ms or -1e9)) >= self.vlm_refresh_ms
        need_reacquire = self.status in ("REACQUIRING", "LOST")
        if need_initial or need_refresh or need_reacquire:
            if self.worker.submit(frame, description, timestamp_ms):
                self.last_vlm_submit_ms = timestamp_ms

    def _apply_grounding(self, frame: np.ndarray, result: GroundingResult, timestamp_ms: float) -> None:
        self.last_vlm_sync_ms = timestamp_ms
        if result.source in ("vlm_rate_limited", "vlm_api_error"):
            self.vlm_error_streak += 1
            backoff_ms = min(30000.0, 4000.0 * (2 ** (self.vlm_error_streak - 1)))
            self.vlm_backoff_until_ms = timestamp_ms + backoff_ms
            return

        self.vlm_error_streak = 0
        self.vlm_backoff_until_ms = -1e9

        if not result.found or result.bbox_px is None:
            self.missing_streak += 1
            if self.missing_streak >= 2 or not self.appearance.valid:
                self.status = "LOST"
                self.last_geom = None
                self.velocity_px_s = (0.0, 0.0)
            return

        # Always fit the appearance model on the exact frame the VLM grounded
        # (never on a later frame where the object may have moved or exited).
        fit_frame = result.source_frame if result.source_frame is not None else frame
        if self.appearance.fit(fit_frame, result.bbox_px):
            x, y, bw, bh = result.bbox_px
            h, w = frame.shape[:2]
            pad = max(24, int(0.45 * max(bw, bh)))
            roi = (max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad))
            raw_mask, conf = self.appearance.segment_roi(frame, roi)
            clean = clean_binary_mask(
                raw_mask,
                expected_center=result.point_px,
                expected_area=float(bw * bh) * 0.65,
                min_area_px=self.min_area_px,
            )
            geom = extract_mask_geometry(clean)
            if geom is not None and conf >= 0.35:
                self.last_geom = geom
                self._last_mask = clean
                self.missing_streak = 0
                self.status = "TRACKING"

    def process_frame(
        self, frame: np.ndarray, timestamp_ms: float, description: str
    ) -> Tuple[Dict[str, Any], np.ndarray]:
        """Process one BGR frame and return (structured_metrics_dict, binary_mask)."""
        t0 = time.perf_counter()
        h, w = frame.shape[:2]
        diag = max(1.0, math.hypot(w, h))
        dt_s = max(1e-3, (timestamp_ms - self.last_ts_ms) / 1000.0) if self.last_ts_ms is not None else 1.0 / 30.0

        # 1. Initial bootstrap for finite video files (runs once on frame 0 if enabled)
        if self.sync_initial_grounding and self.frame_idx == 0 and self.last_vlm_sync_ms is None:
            init_res = self.grounder.ground(frame, description, timestamp_ms)
            self._apply_grounding(frame, init_res, timestamp_ms)
            self.last_vlm_submit_ms = timestamp_ms
        else:
            # Poll any completed async grounding result (non-blocking)
            grounding = self.worker.poll_result()
            if grounding is not None:
                self._apply_grounding(frame, grounding, timestamp_ms)

            # Trigger async grounder if due (never blocks frame loop)
            self._maybe_trigger_grounder(frame, timestamp_ms, description)

        # 3. Fast local mask propagation
        mask = np.zeros((h, w), dtype=np.uint8)
        geom: Optional[MaskGeometry] = None
        displacement = [0.0, 0.0]

        if self.appearance.valid:
            roi = self._predict_roi((h, w), dt_s)
            raw_mask, conf = self.appearance.segment_roi(frame, roi)
            exp_center = None
            exp_area = None
            if self.last_geom is not None:
                exp_center = (
                    self.last_geom.centroid_px[0] + self.velocity_px_s[0] * dt_s,
                    self.last_geom.centroid_px[1] + self.velocity_px_s[1] * dt_s,
                )
                exp_area = float(self.last_geom.area_px)

            clean = clean_binary_mask(
                raw_mask,
                expected_center=exp_center,
                expected_area=exp_area,
                min_area_px=self.min_area_px,
            )
            cand = extract_mask_geometry(clean)

            # Temporal sanity check: reject impossible teleports or huge area spikes
            accepted = False
            if cand is not None and conf >= 0.50:
                if self.last_geom is None or self.status != "TRACKING":
                    accepted = True
                else:
                    jump = math.hypot(
                        cand.centroid_px[0] - self.last_geom.centroid_px[0],
                        cand.centroid_px[1] - self.last_geom.centroid_px[1],
                    )
                    area_ratio = cand.area_px / max(1.0, float(self.last_geom.area_px))
                    if jump <= self.max_jump_frac * diag and 0.18 <= area_ratio <= 4.5:
                        accepted = True

            if accepted and cand is not None:
                mask = clean
                geom = cand
                if self.last_geom is not None:
                    dx = geom.centroid_px[0] - self.last_geom.centroid_px[0]
                    dy = geom.centroid_px[1] - self.last_geom.centroid_px[1]
                    displacement = [round(dx, 2), round(dy, 2)]
                    # Smooth velocity estimate (EMA)
                    alpha = 0.45
                    self.velocity_px_s = (
                        alpha * (dx / dt_s) + (1.0 - alpha) * self.velocity_px_s[0],
                        alpha * (dy / dt_s) + (1.0 - alpha) * self.velocity_px_s[1],
                    )
                self.last_geom = geom
                self._last_mask = mask
                self.missing_streak = 0
                self.status = "TRACKING"
            else:
                self.missing_streak += 1
                self.velocity_px_s = (self.velocity_px_s[0] * 0.5, self.velocity_px_s[1] * 0.5)
                if self.missing_streak <= self.lost_grace_frames:
                    self.status = "REACQUIRING"
                else:
                    self.status = "LOST"
                    self.last_geom = None
                    self.velocity_px_s = (0.0, 0.0)
        else:
            self.status = "REACQUIRING" if self.worker.in_flight else "LOST"

        proc_ms = max(1e-3, (time.perf_counter() - t0) * 1000.0)
        fps_instant = 1000.0 / proc_ms
        vlm_sync_age_ms = (
            round(max(0.0, timestamp_ms - self.last_vlm_sync_ms), 2)
            if self.last_vlm_sync_ms is not None
            else None
        )

        record: Dict[str, Any] = {
            "frame_idx": self.frame_idx,
            "timestamp_ms": round(timestamp_ms, 2),
            "status": self.status,
            "centroid_px": [round(geom.centroid_px[0], 2), round(geom.centroid_px[1], 2)] if geom else None,
            "centroid_norm": [round(geom.centroid_norm[0], 4), round(geom.centroid_norm[1], 4)] if geom else None,
            "bbox": list(geom.bbox) if geom else None,
            "orientation_deg": round(geom.orientation_deg, 2) if geom else None,
            "obb_points": geom.obb_points if geom else None,
            "area_px": geom.area_px if geom else 0,
            "area_pct": round(geom.area_pct, 4) if geom else 0.0,
            "displacement_px": displacement if geom else [0.0, 0.0],
            "velocity_px_s": [round(self.velocity_px_s[0], 2), round(self.velocity_px_s[1], 2)],
            "fps_instant": round(fps_instant, 1),
            "proc_ms": round(proc_ms, 2),
            "vlm_sync_age_ms": vlm_sync_age_ms,
        }

        self.frame_idx += 1
        self.last_ts_ms = timestamp_ms
        return record, mask

    def close(self) -> None:
        self.worker.close()


def render_overlay(
    frame: np.ndarray, mask: np.ndarray, record: Dict[str, Any], prompt: str
) -> np.ndarray:
    """Draw semi-transparent mask, cleaned contour, OBB, centroid crosshair, orientation arrow, and HUD."""
    vis = frame.copy()
    status = record["status"]
    color_map = {
        "TRACKING": (40, 220, 90),
        "REACQUIRING": (0, 195, 255),
        "LOST": (45, 65, 235),
    }
    badge_color = color_map.get(status, (200, 200, 200))

    if record["area_px"] > 0 and mask is not None and np.any(mask > 0):
        # Semi-transparent mask tint
        overlay = vis.copy()
        overlay[mask > 0] = (0, 210, 120)
        vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)

        # Cleaned mask contour
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (0, 255, 160), 2)

        # Tight AABB
        if record["bbox"]:
            x, y, bw, bh = record["bbox"]
            cv2.rectangle(vis, (x, y), (x + bw, y + bh), (255, 210, 60), 1)

        # Oriented bounding box
        if record.get("obb_points"):
            pts = np.array(record["obb_points"], dtype=np.int32)
            cv2.polylines(vis, [pts], True, (255, 120, 40), 2)

        # Centroid crosshair & principal-axis orientation arrow
        if record["centroid_px"] is not None:
            cx, cy = int(round(record["centroid_px"][0])), int(round(record["centroid_px"][1]))
            cv2.drawMarker(vis, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)
            angle_rad = math.radians(record["orientation_deg"] or 0.0)
            arrow_len = max(24, int(0.45 * max(record["bbox"][2], record["bbox"][3]))) if record["bbox"] else 30
            ex = int(round(cx + arrow_len * math.cos(angle_rad)))
            ey = int(round(cy + arrow_len * math.sin(angle_rad)))
            cv2.arrowedLine(vis, (cx, cy), (ex, ey), (0, 255, 255), 2, tipLength=0.25)

    # Top HUD bar
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 56), (20, 24, 30), -1)
    cv2.rectangle(vis, (8, 8), (146, 34), badge_color, -1)
    cv2.putText(vis, status, (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (10, 10, 10), 2, cv2.LINE_AA)

    hud_top = f"FPS: {record['fps_instant']:.1f} | Area: {record['area_px']}px ({record['area_pct']:.2f}%)"
    if record["orientation_deg"] is not None:
        hud_top += f" | Angle: {record['orientation_deg']:.1f} deg"
    cv2.putText(vis, hud_top, (158, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 245), 1, cv2.LINE_AA)

    age = f"{record['vlm_sync_age_ms']:.0f}ms" if record["vlm_sync_age_ms"] is not None else "pending"
    hud_bot = f'Prompt: "{prompt[:48]}" | VLM age: {age}'
    cv2.putText(vis, hud_bot, (10, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 200, 215), 1, cv2.LINE_AA)
    return vis
