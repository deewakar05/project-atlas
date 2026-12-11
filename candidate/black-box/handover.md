# ATLAS-6R Cell 04 — Engineering Black Box Handover

Read this brief before modifying the controller. It reconciles all 7 raw shift logs (`assessment/level-02/shift-records/01..07`) against simulator source code and live traces.

## 1. Verified Ground Truth & Physical Limits
- **Tool & Module Geometry (`packages/robot-model/index.js`, `packages/collision-engine/index.js`, `01_shift_alpha_log.md`):** `dTool = 0.14 m`, max wrist reach `0.80 m`. `EM-01` is `0.07 × 0.07 × 0.08 m` and its carried OBB is included in swept collision checks (need `>= 0.04 m` half-height + safety margin above obstacles).
- **Speed Envelope (`REC-02`, `docs/API_AND_ROBOT.md`):** Legal `speedScale` is **`[0.05, 1.0]`** (each move adds `0.15 s` dispatch/settle overhead; gripper open/close takes `0.35 s`).
- **IK Branch Continuity (`REC-03`, `packages/kinematics/index.js`):** Always pass `{ seedJoints: prevJoints }` to `solveIK` so branches sort by `jointSpaceDistance` and avoid ~180° J4/J6 wrist flips.
- **Grasp & Release Limits (`packages/robot-model/index.js`, `packages/simulation-engine/index.js`, `MC-412`):** Grasp capture envelope is `32 mm` XY / `28 mm` Z; releasing `> 45 mm` above the platform triggers `UNSAFE_DROP_HEIGHT`; placement tolerance is `25 mm` XY / `12 mm` Z.
- **Current Workcell State (`MC-412`, `REC-06`):**
  - Central barrier upgraded to **`0.42 m`** tall.
  - Processing Station B shifted `+40 mm` in `+Y` (`y = 0.38 m` in `soak_test_fault`) with bounded sensor noise (`maxPositionError <= 0.012 m`, `0.010 m` in `soak_test_fault`).
  - Station A exhibits a transient first-attempt **`GRIPPER_SLIP_FAULT`** pending hardware jaw replacement; recover in software via `openGripper()` + retry `closeGripper()`.
  - New `efficiency_corridor` layout combines a lower baffle (`zTop = 0.28 m`) and an overhead duct (`zBottom = 0.62 m`).

## 2. Outdated or False Claims (DO NOT REPEAT)
| Status | Claim from Raw Shift Logs | Verified Truth & Source |
|---|---|---|
| **OBSOLETE** | `baffle_main` is `0.28 m` tall; `z = 0.36 m` clears all central barriers (`01_shift_alpha_log.md`). | Superseded by **`MC-412`**: barrier is now **`0.42 m`** tall. Always plan dynamically from `env.obstacles`. |
| **FALSE** | Max safe `speedScale` is `0.80` (`02_experiment_speed_cap.json`, `05_shift_beta_contradiction.md`). | **`REC-02`** engine response itself confirms valid range is **`[0.05, 1.0]`**. `1.0` is legal and verified. |
| **MISDIAGNOSED** | Station A grasp failure is an IK bug requiring edits to `packages/kinematics/index.js` (`05_shift_beta_contradiction.md`). | **`REC-06`** proves IK landed at `dXY = 9.4 mm` (`<< 32 mm`). Root cause is **`GRIPPER_SLIP_FAULT`**; never modify `packages/`. |

## 3. Key Code Files & Next Actions
- **Edit here:** `candidate/controller/missionController.js` and `candidate/strategies/motionPlanner.js` (pure JS modules, zero hardcoded coordinates).
- **Protected (read-only):** `packages/*` and `scenarios/public/*`.
- **Open items from `REC-07` resolved:** Controller averages multi-sample noisy poses (cutting `±10 mm` noise to `~2 mm` placement error), detects and recovers from `GRIPPER_SLIP_FAULT`, and plans dynamically across combined obstacle + shift + noise + fault scenarios.
- **Verification commands:** `npm run benchmark -- --compare-baseline` and `npm run validate -- --level 2`.
