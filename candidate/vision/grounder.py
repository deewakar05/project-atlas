"""
Pluggable asynchronous plain-English visual grounder for Level 3.

Supports:
  1. Live VLM/LLM REST APIs configured purely via environment variables / .env:
     - OpenAI-compatible `/chat/completions` endpoints
     - Google Gemini REST `:generateContent` endpoints
  2. Offline / local mode (zero API key required):
     - Explicit mock JSON response (`mock_json`)
     - Lightweight HSV color + spatial-cue local heuristic grounder
  3. Non-blocking background worker thread (`AsyncGrounderWorker`) so slow
     VLM/LLM calls never stall the high-FPS frame loop.
"""

from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


GROUNDING_SYSTEM_PROMPT = (
    "You are a precise visual grounding engine for robotics. "
    "Locate the single object in the image that best matches the user's plain-English description. "
    "Respond ONLY with valid JSON (no markdown fences) matching this exact schema:\n"
    '{"found": true/false, "confidence": 0.0-1.0, '
    '"bbox_norm": [x_min, y_min, x_max, y_max], '
    '"point_norm": [cx, cy], "reason": "short note"}\n'
    "All coordinates must be normalized floats in [0.0, 1.0]. "
    "If the described object is NOT visible in the image, return "
    '{"found": false, "confidence": 0.0, "bbox_norm": null, "point_norm": null, "reason": "not visible"}.'
)


def load_dotenv(env_path: Optional[Path] = None) -> None:
    """Minimal zero-dependency .env loader (does not overwrite existing env vars)."""
    candidates = [env_path] if env_path else [
        Path(__file__).resolve().parent / ".env",
        Path.cwd() / ".env",
    ]
    for path in candidates:
        if path and path.is_file():
            for raw_line in path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = val


@dataclass
class GroundingResult:
    found: bool
    confidence: float
    bbox_px: Optional[Tuple[int, int, int, int]]  # (x, y, w, h)
    point_px: Optional[Tuple[int, int]]
    timestamp_ms: float
    latency_ms: float
    source: str
    reason: str = ""
    source_frame: Optional[np.ndarray] = None


def _extract_json_object(text: str) -> Dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"No JSON object found in VLM response: {text[:200]!r}")
    return json.loads(cleaned[start : end + 1])


def _encode_frame_jpeg_b64(frame: np.ndarray, max_dim: int = 640, quality: int = 80) -> str:
    h, w = frame.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    resized = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1.0 else frame
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode frame to JPEG.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _norm_to_pixel_result(
    parsed: Dict[str, Any],
    frame_shape: Tuple[int, int],
    timestamp_ms: float,
    latency_ms: float,
    source: str,
) -> GroundingResult:
    h, w = frame_shape
    found = bool(parsed.get("found", False))
    conf = float(parsed.get("confidence", 0.0))
    reason = str(parsed.get("reason", ""))
    bbox_norm = parsed.get("bbox_norm")
    point_norm = parsed.get("point_norm")

    if not found or not bbox_norm or len(bbox_norm) != 4:
        return GroundingResult(
            found=False,
            confidence=conf,
            bbox_px=None,
            point_px=None,
            timestamp_ms=timestamp_ms,
            latency_ms=latency_ms,
            source=source,
            reason=reason,
        )

    x1_raw, y1_raw, x2_raw, y2_raw = [float(v) for v in bbox_norm]
    if max(abs(x1_raw), abs(y1_raw), abs(x2_raw), abs(y2_raw)) > 1.5:
        if max(x1_raw, y1_raw, x2_raw, y2_raw) <= 1000.0:
            x1_raw, y1_raw, x2_raw, y2_raw = x1_raw / 1000.0, y1_raw / 1000.0, x2_raw / 1000.0, y2_raw / 1000.0
        else:
            x1_raw, y1_raw, x2_raw, y2_raw = x1_raw / w, y1_raw / h, x2_raw / w, y2_raw / h

    x1 = int(np.clip(min(x1_raw, x2_raw) * w, 0, w - 1))
    y1 = int(np.clip(min(y1_raw, y2_raw) * h, 0, h - 1))
    x2 = int(np.clip(max(x1_raw, x2_raw) * w, 0, w))
    y2 = int(np.clip(max(y1_raw, y2_raw) * h, 0, h))
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    if point_norm and len(point_norm) == 2:
        px_raw, py_raw = float(point_norm[0]), float(point_norm[1])
        if max(abs(px_raw), abs(py_raw)) > 1.5:
            if max(px_raw, py_raw) <= 1000.0:
                px_raw, py_raw = px_raw / 1000.0, py_raw / 1000.0
            else:
                px_raw, py_raw = px_raw / w, py_raw / h
        px = int(np.clip(px_raw * w, 0, w - 1))
        py = int(np.clip(py_raw * h, 0, h - 1))
    else:
        px = x1 + bw // 2
        py = y1 + bh // 2

    return GroundingResult(
        found=True,
        confidence=conf,
        bbox_px=(x1, y1, bw, bh),
        point_px=(px, py),
        timestamp_ms=timestamp_ms,
        latency_ms=latency_ms,
        source=source,
        reason=reason,
    )


class VisionGrounder:
    """Pluggable plain-English visual grounder supporting live REST APIs and offline mode."""

    COLOR_RANGES_HSV: Dict[str, List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]] = {
        "red": [((0, 90, 70), (10, 255, 255)), ((170, 90, 70), (180, 255, 255))],
        "crimson": [((0, 90, 70), (10, 255, 255)), ((170, 90, 70), (180, 255, 255))],
        "orange": [((11, 100, 80), (24, 255, 255))],
        "yellow": [((25, 90, 80), (36, 255, 255))],
        "green": [((37, 70, 60), (85, 255, 255))],
        "cyan": [((86, 80, 70), (102, 255, 255))],
        "blue": [((100, 80, 60), (132, 255, 255))],
        "purple": [((133, 60, 60), (165, 255, 255))],
        "pink": [((155, 50, 100), (172, 255, 255))],
        "white": [((0, 0, 200), (180, 40, 255))],
        "silver": [((0, 0, 140), (180, 45, 235))],
        "black": [((0, 0, 0), (180, 255, 50))],
    }

    def __init__(
        self,
        mode: str = "auto",
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout_s: Optional[float] = None,
        mock_json: Optional[str] = None,
        simulated_offline_latency_ms: float = 0.0,
    ) -> None:
        load_dotenv()
        self.api_url = (api_url or os.environ.get("VISION_API_URL") or "").strip()
        self.api_key = (api_key or os.environ.get("VISION_API_KEY") or "").strip()
        self.model = (model or os.environ.get("VISION_MODEL") or "gpt-4o-mini").strip()
        self.timeout_s = float(timeout_s or os.environ.get("VISION_TIMEOUT_S") or 12.0)
        self.simulated_offline_latency_ms = simulated_offline_latency_ms
        self.mock_payload: Optional[Dict[str, Any]] = None

        if mock_json:
            p = Path(mock_json)
            raw = p.read_text(encoding="utf-8") if p.is_file() else mock_json
            self.mock_payload = json.loads(raw)

        has_live_creds = bool(self.api_key and self.api_url and self.api_key != "your-api-key-here")
        if mode == "live" and not has_live_creds:
            raise RuntimeError("Live mode requested but VISION_API_URL / VISION_API_KEY are not configured.")
        self.mode = "live" if (mode == "live" or (mode == "auto" and has_live_creds)) else "offline"

    def ground(self, frame: np.ndarray, prompt: str, timestamp_ms: float) -> GroundingResult:
        t0 = time.perf_counter()
        if self.mode == "live":
            try:
                parsed = self._call_live_api(frame, prompt)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                return _norm_to_pixel_result(parsed, frame.shape[:2], timestamp_ms, latency_ms, "vlm_api")
            except urllib.error.HTTPError as exc:
                latency_ms = (time.perf_counter() - t0) * 1000.0
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="ignore")[:180]
                except Exception:
                    pass
                source_tag = "vlm_rate_limited" if exc.code == 429 else "vlm_api_error"
                print(
                    f"[VisionGrounder] Live API HTTP {exc.code} ({latency_ms:.0f}ms): {exc.reason} {err_body}",
                    flush=True,
                )
                return GroundingResult(
                    found=False,
                    confidence=0.0,
                    bbox_px=None,
                    point_px=None,
                    timestamp_ms=timestamp_ms,
                    latency_ms=latency_ms,
                    source=source_tag,
                    reason=f"HTTP {exc.code}: {exc.reason}",
                )
            except Exception as exc:
                latency_ms = (time.perf_counter() - t0) * 1000.0
                print(f"[VisionGrounder] Live API error ({latency_ms:.0f}ms): {exc}", flush=True)
                return GroundingResult(
                    found=False,
                    confidence=0.0,
                    bbox_px=None,
                    point_px=None,
                    timestamp_ms=timestamp_ms,
                    latency_ms=latency_ms,
                    source="vlm_api_error",
                    reason=f"API error: {exc}",
                )

        if self.simulated_offline_latency_ms > 0:
            time.sleep(self.simulated_offline_latency_ms / 1000.0)

        if self.mock_payload is not None:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return _norm_to_pixel_result(self.mock_payload, frame.shape[:2], timestamp_ms, latency_ms, "mock_json")

        return self._ground_offline_heuristic(frame, prompt, timestamp_ms, t0)

    def _call_live_api(self, frame: np.ndarray, prompt: str) -> Dict[str, Any]:
        img_b64 = _encode_frame_jpeg_b64(frame)
        is_gemini = "generativelanguage.googleapis.com" in self.api_url or ":generateContent" in self.api_url

        if is_gemini:
            url = self.api_url
            if "key=" not in url:
                sep = "&" if "?" in url else "?"
                url = f"{url}{sep}key={self.api_key}"
            body = {
                "contents": [
                    {
                        "parts": [
                            {"text": f"{GROUNDING_SYSTEM_PROMPT}\n\nTarget object: {prompt}"},
                            {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}},
                        ]
                    }
                ],
                "generationConfig": {"temperature": 0.0},
            }
            headers = {"Content-Type": "application/json"}
            req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            return _extract_json_object(text)

        # OpenAI-compatible Chat Completions endpoint
        body = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 200,
            "messages": [
                {"role": "system", "content": GROUNDING_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"Target object: {prompt}"},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                    ],
                },
            ],
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        req = urllib.request.Request(self.api_url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["choices"][0]["message"]["content"]
        return _extract_json_object(text)

    def _ground_offline_heuristic(
        self, frame: np.ndarray, prompt: str, timestamp_ms: float, t0: float
    ) -> GroundingResult:
        """Local color + spatial-cue grounder for zero-key development and verification."""
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_prompt = prompt.lower()

        matched_colors = [c for c in self.COLOR_RANGES_HSV if re.search(rf"\b{c}\b", lower_prompt)]
        if matched_colors:
            mask = np.zeros((h, w), dtype=np.uint8)
            for c in matched_colors:
                for lo, hi in self.COLOR_RANGES_HSV[c]:
                    mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(lo), np.array(hi)))
        else:
            # Fallback: salient high-saturation / high-contrast foreground blobs
            sat = hsv[:, :, 1]
            _, mask = cv2.threshold(sat, 90, 255, cv2.THRESH_BINARY)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        best_idx = -1
        best_score = -1e9
        min_area = max(80, int(0.0005 * h * w))

        for idx in range(1, num_labels):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
            score = float(area)
            if "left" in lower_prompt:
                score *= max(0.1, 1.5 - (cx / w))
            elif "right" in lower_prompt:
                score *= max(0.1, 0.5 + (cx / w))
            if "top" in lower_prompt or "upper" in lower_prompt:
                score *= max(0.1, 1.5 - (cy / h))
            elif "bottom" in lower_prompt or "lower" in lower_prompt:
                score *= max(0.1, 0.5 + (cy / h))
            if "center" in lower_prompt or "middle" in lower_prompt:
                dist = np.hypot((cx - w * 0.5) / w, (cy - h * 0.5) / h)
                score *= max(0.1, 1.4 - dist)
            if score > best_score:
                best_score = score
                best_idx = idx

        latency_ms = (time.perf_counter() - t0) * 1000.0
        if best_idx == -1:
            return GroundingResult(
                found=False,
                confidence=0.0,
                bbox_px=None,
                point_px=None,
                timestamp_ms=timestamp_ms,
                latency_ms=latency_ms,
                source="offline_heuristic",
                reason="No matching foreground region found.",
            )

        x = int(stats[best_idx, cv2.CC_STAT_LEFT])
        y = int(stats[best_idx, cv2.CC_STAT_TOP])
        bw = int(stats[best_idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[best_idx, cv2.CC_STAT_HEIGHT])
        cx, cy = int(round(centroids[best_idx][0])), int(round(centroids[best_idx][1]))
        return GroundingResult(
            found=True,
            confidence=0.88,
            bbox_px=(x, y, bw, bh),
            point_px=(cx, cy),
            timestamp_ms=timestamp_ms,
            latency_ms=latency_ms,
            source="offline_heuristic",
            reason=f"Matched offline cues ({', '.join(matched_colors) or 'salient'}).",
        )


class AsyncGrounderWorker:
    """Single-slot non-blocking background worker for VLM/LLM grounding calls."""

    def __init__(self, grounder: VisionGrounder) -> None:
        self.grounder = grounder
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = False
        self._pending: Optional[Tuple[np.ndarray, str, float]] = None
        self._in_flight = False
        self._latest_result: Optional[GroundingResult] = None
        self._has_unread = False
        self._thread = threading.Thread(target=self._run_loop, name="vision-grounder", daemon=True)
        self._thread.start()

    @property
    def in_flight(self) -> bool:
        with self._lock:
            return self._in_flight

    def submit(self, frame: np.ndarray, prompt: str, timestamp_ms: float) -> bool:
        """Queue a grounding request without blocking. Returns False if a call is already in flight."""
        with self._lock:
            if self._in_flight:
                return False
            self._pending = (frame.copy(), prompt, timestamp_ms)
            self._in_flight = True
            self._event.set()
            return True

    def poll_result(self) -> Optional[GroundingResult]:
        """Non-blocking check for a newly completed grounding result."""
        with self._lock:
            if not self._has_unread:
                return None
            self._has_unread = False
            return self._latest_result

    def _run_loop(self) -> None:
        while not self._stop:
            self._event.wait(timeout=0.05)
            self._event.clear()
            with self._lock:
                job = self._pending
                self._pending = None
            if job is None:
                continue
            frame, prompt, ts = job
            result = self.grounder.ground(frame, prompt, ts)
            result.source_frame = frame
            with self._lock:
                self._latest_result = result
                self._has_unread = True
                self._in_flight = False

    def close(self) -> None:
        self._stop = True
        self._event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
