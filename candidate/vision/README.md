# Level 3 — Live Prompt-Driven Object Segmentation & Localization

High-FPS, CPU-only computer vision pipeline that decouples asynchronous plain-English VLM/LLM grounding from a fast local pixel-level segmentation, morphological cleaning, and spatial geometry loop.

## Architecture
- **`grounder.py`** — `VisionGrounder` + non-blocking `AsyncGrounderWorker` thread. Automatically supports **OpenAI-compatible** (`/v1/chat/completions`) and **Google Gemini REST** (`:generateContent`) endpoints via environment variables / `.env`, plus an **offline/mock mode** (mock JSON or local HSV+spatial heuristic) for zero-key testing.
- **`segmenter_tracker.py`** — `FastSegmenterTracker` exposing `process_frame(frame, timestamp_ms, description) -> (record, mask)` for both video files and live streams. Fits a fast foreground-vs-background HSV + CIELAB appearance model from each grounding box, propagates the pixel-level binary mask inside a velocity-predicted ROI, cleans it with morphological open/close + connected-component selection, and computes exact centroid, area, tight AABB, oriented bounding box, principal-axis angle $\theta$, displacement, and velocity directly from the binary mask.
- **`runner.py`** — Unified CLI for `--video <file>` and `--live <camera|frame_dir|stream>`, saving `out/tracks.jsonl` and `out/annotated.mp4` (plus optional `--display` live preview).
- **`test_and_benchmark.py`** — Automated mask-geometry unit test, end-to-end occlusion/absence lifecycle test (`TRACKING → REACQUIRING → LOST → TRACKING`), and 200-frame CPU FPS benchmark.

## Quick Setup (< 1 Minute)

```bash
python3 -m venv candidate/vision/.venv
source candidate/vision/.venv/bin/activate
pip install -r candidate/vision/requirements.txt
```

## Run Verification & CPU FPS Benchmark (Offline / Zero API Key)

```bash
python candidate/vision/test_and_benchmark.py
```

Generates `candidate/vision/out/tracks.jsonl` and `candidate/vision/out/annotated.mp4` and prints mean/p95 ms and sustained CPU FPS.

## Live Evaluator Drop-In (Zero Code Edits)

1. Export the evaluator's live VLM credentials (or copy `candidate/vision/.env.example` to `candidate/vision/.env` — never commit `.env`):
   ```bash
   # OpenAI-compatible example:
   export VISION_API_URL="https://api.openai.com/v1/chat/completions"
   export VISION_API_KEY="sk-..."
   export VISION_MODEL="gpt-4o-mini"

   # OR Google Gemini REST example:
   # export VISION_API_URL="https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
   # export VISION_API_KEY="AIza..."
   # export VISION_MODEL="gemini-2.5-flash"
   ```
2. Run on any unseen video file or live stream:
   ```bash
   # Complete video file
   python candidate/vision/runner.py --video path/to/video.mp4 --prompt "the red coffee mug near the left edge"

   # Live webcam (add --display for live HUD window; press q to quit)
   python candidate/vision/runner.py --live 0 --prompt "the silver wrench" --display

   # Live frame directory stream
   python candidate/vision/runner.py --live path/to/frames/ --prompt "the person holding a backpack"
   ```
