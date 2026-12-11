# Engineering AI Collaboration Log (`ai_chat.md`)

- **Project:** PROJECT ATLAS — Autonomous Robotics & Live Vision Challenge
- **Candidate:** Deewakar Kumar (`deewakar-kumar` branch)
- **Date:** 2026-12-11
- **Scope:** Levels 1–3 (`candidate/controller/`, `candidate/strategies/`, `candidate/black-box/`, `candidate/experiments/`, `candidate/vision/`, `candidate/notes/`)
- **Working Protocol:** All code changes restricted to `candidate/`; zero modifications to `packages/` or `scenarios/public/`; every agent proposal independently verified via CLI simulations, unit tests, and official validators.

---

## Session 1 — Level 1: Dynamic 3D Motion Planning & Fault Recovery

### Engineering Prompt
> Implement a fault-resilient ATLAS-6R mission controller that dynamically reads object, destination, and obstacle poses, clears all 5 public scenarios (`baseline`, `obstacle_barrier`, `obstacle_pillar_shifted`, `obstacle_inner_block`, `soak_test_fault`), passes a custom obstacle scenario, and unlocks Level 2.

### Agent Proposal & Architecture
- Selected JavaScript (`js-module`) for Levels 1–2 so `solveIK` and `checkCollision` execute in-process with zero HTTP overhead and run identically in both CLI and the Three.js 3D browser dashboard.
- Split logic cleanly into `candidate/strategies/motionPlanner.js` (direct swept-segment check → dynamically generated 1- and 2-waypoint overhead/lateral detours ranked by joint-velocity time → deterministic cylindrical-grid Dijkstra roadmap + shortcutting) and `candidate/controller/missionController.js` (multi-sample pose averaging under bounded sensor noise + `GRIPPER_SLIP_FAULT` recovery loop).

### Bugs Caught & Independent Verification
- **API Schema Mismatch Caught on First Sim Run:** Initial controller failed with `Cannot read properties of undefined (reading 'position')`. Inspected `packages/kinematics/index.js` directly and confirmed `computeFK(q).data` exposes `tcp.position` (not `endEffector.position`) and `solveIK.data.allSolutions` returns `{ joints, branch, distanceFromSeed }` objects rather than raw 6-element arrays.
- **Verification (`npm run validate -- --level 1`):** All 5 public scenarios + clean-reset repeatability passed with `0` collisions and `0` constraint violations (`baseline`: `4.9982 s`, `soak_test_fault`: `6.7094 s`, `dXY = 2.1 mm`). Custom scenario `candidate/experiments/custom_dual_corridor.json` passed (`6.9806 s`, `dXY = 5.36 mm`).

---

## Session 2 — Level 2: Engineering Black Box & Efficiency Optimization

### Engineering Prompt
> Reconcile all 7 shift records in `assessment/level-02/shift-records/` into a persistent Black Box under `candidate/black-box/`, capture the pre-optimization baseline across all 6 scenarios (including `efficiency_corridor`), optimize cycle time and joint movement safely, and validate Level 2.

### Agent Proposal & Implementation
- **Part A (Black Box):** Built a dual-format persistent handover in `candidate/black-box/` (`handover.json`, `handover.md`, and `store.js` implementing `saveEntry`, `listEntries`, `queryEntries`, `exportHandover`) separating **8 verified facts** from **3 debunked/obsolete claims**:
  1. `01_shift_alpha_log.md` `0.28 m` barrier / `z = 0.36 m` clearance → **OBSOLETE** (superseded by `MC-412`: `0.42 m` barrier).
  2. `REC-02` / `05_shift_beta_contradiction.md` `speedScale <= 0.80` cap → **FALSE** (contradicted by simulator error string `"must be within [0.05, 1]"`).
  3. `05_shift_beta_contradiction.md` IK rewrite blame → **MISDIAGNOSED** (refuted by `REC-06`: `dXY = 9.4 mm << 32 mm`; true fault was `GRIPPER_SLIP_FAULT`).
- **Part B (Baseline & Optimization):**
  - Saved pre-optimization baseline to `candidate/experiments/baseline_metrics.json` (`12/12 PASS`, `avgTime = 5.7314 s`, `avgJoint = 9.9320 rad`, `avgPath = 2.0195 m`, `avgCmds = 9.5`).
  - Eliminated rigid 4-stop vertical staging (`0.15 s` overhead per move), enabled direct multi-branch swept planning (`planBestBranchPath`), added inter-obstacle corridor height sampling, applied binary-search joint-midpoint tightening, set `speedScale = 1.0`, preserved `pickYaw` when `yawTolerance == null`, and removed redundant re-align moves on `GRIPPER_SLIP_FAULT`.

---

## Session 3 — Candidate-Initiated Hardening & Adversarial Stress Testing

### Engineering Review (Candidate Challenge)
> Passing the public Level 1 validator does not prove the controller generalizes to unseen evaluation layouts. Audit weak points, harden the planner for arbitrary obstacle geometries, and push efficiency further.

### Weaknesses Identified & Hardening Applied
1. **Rotated obstacles ignored yaw:** Updated `getObstacleBounds()` to project rotated box AABBs using `|cos(yaw)|` and `|sin(yaw)|`.
2. **Narrow azimuth roadmap coverage:** Expanded cylindrical roadmap to full azimuth (`-2.6` to `+2.6 rad` plus start/goal azimuths and vertical lift anchors) and added a **deterministic Mulberry32 bi-directional joint-space RRT-Connect** fallback (zero `Math.random()`).
3. **CPU planning latency:** Moved midpoint refinement (`3` anchors + per-joint coordinate descent) out of the inner candidate loop to refine only the top 3 coarse winning paths, cutting combined Level 1 + Level 2 validation wall-clock time to `15.6 s`.
4. **Sensing & fault margin:** Increased noisy `getObjectPose` averaging to `25` samples, bumped slip retries to `6`, and placed at exact `zOffset = 0.0` first.

### Adversarial Stress Tests & Final Metrics
- Created 3 additional stress tests under `candidate/experiments/` (`stress_rotated_maze.json`, `stress_overhead_slot.json`, `stress_wide_swing.json`). Initial run caught obstacles spawned inside the initial Home arm footprint; adjusted obstacle placement clear of Home and verified **4/4 custom/stress scenarios PASS** with `0` collisions and `0` violations.
- **Final Level 1 + Level 2 Validation (`npm run validate -- --level 1 && npm run validate -- --level 2`):**
  - `baseline`: `4.9982 s` → **`2.8945 s`** (`8 → 4 cmds`)
  - Aggregate across all 6 scenarios: `5.7314 s` → **`3.8728 s` (`-32.43%` time)**, **`-27.59%` joint travel**, **`-38.63%` commands**, `0` collisions, `0` violations.

---

## Session 4 — Level 3: Live Prompt-Driven Object Segmentation & Localization

### Engineering Prompt
> Build a CPU-only, high-FPS (`>= 15 FPS`) computer vision pipeline under `candidate/vision/` supporting both `--video` and `--live` inputs, pluggable async VLM/LLM plain-English grounding via env vars (OpenAI + Gemini REST + offline mode), real morphological mask cleaning and moment-based geometry extraction, absence (`LOST`) resilience, and automated verification/benchmarking.

### Implementation & Real-World Async Bugs Caught During Live Verification
- Built `grounder.py` (`VisionGrounder` + daemon `AsyncGrounderWorker`), `segmenter_tracker.py` (`FastSegmenterTracker`, `AppearanceModel`, `clean_binary_mask`, `extract_mask_geometry`, `render_overlay`), `runner.py`, and `test_and_benchmark.py`.
- **Bug #1 — Finite Video File Outpaced Async VLM Startup:** Reading 120 frames from a local `.mp4` finished in ~60 ms before the first 180 ms async VLM call returned (`TRACKING = 0`, `REACQUIRING = 120`).
  - *Fix:* Added one-time frame-0 grounding bootstrap (`sync_initial_grounding=True`) in `--video` file mode while keeping all subsequent frames and `--live` mode 100% non-blocking async.
- **Bug #2 — Stale Async VLM Bounding Box Corrupted Appearance Model During Occlusion:** Inspecting `candidate/vision/out/tracks.jsonl` showed an async VLM job submitted on frame 24 returning on frame 62 (during target absence) and fitting the appearance model onto frame 62's empty background patch at frame 24's coordinates.
  - *Fix:* Attached `source_frame` to `GroundingResult` inside `AsyncGrounderWorker` so `_apply_grounding()` always fits the appearance model on the exact frame the VLM grounded before segmenting the live frame.

### Final Level 3 Verification (`python candidate/vision/test_and_benchmark.py`)
- **Synthetic Mask-Geometry Unit Test (3 rotated shapes + salt noise + internal hole):** 3/3 PASS (`dC = 0.00 px`, `dArea = 0.00–0.07%`, `dTheta = 0.00–0.54°`).
- **End-to-End Video + Occlusion Lifecycle (180 ms simulated async VLM):** PASS — **`203.5 FPS`** (`4.91 ms` mean, `8.15 ms` p95), **`19/19`** absent zero-mask `LOST` frames (zero hallucinations), **`35/35`** clean re-acquired `TRACKING` frames, outputs saved to `candidate/vision/out/tracks.jsonl` and `candidate/vision/out/annotated.mp4`.
- **Sustained CPU Benchmark (200 frames @ `640×480`):** PASS — **`567.7 FPS`** (`1.76 ms` mean, `2.49 ms` p95 vs. `>= 15.0 FPS` target).

---

## Compliance & Audit Summary

| Check | Status | Evidence |
|---|---|---|
| Protected core untouched (`packages/`, `scenarios/public/`) | Verified | `git status` & commits restricted to `candidate/` and `assessment/results.json` |
| Secrets hygiene (no real API keys committed) | Verified | `candidate/vision/.gitignore` excludes `.env` and `.venv/`; `.env.example` template only |
| Deterministic repeatability | Verified | Identical Level 1 baseline resets + seeded Mulberry32 RRT-Connect fallback |
| Independent verification of all AI-assisted changes | Verified | 4 concrete bugs caught and fixed via direct source inspection, `tracks.jsonl` trace analysis, and automated tests |
