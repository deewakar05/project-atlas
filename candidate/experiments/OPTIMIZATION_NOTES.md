# Level 2 — Efficiency Optimization Notes

## 1. Baseline Bottleneck Diagnosis
From `candidate/experiments/baseline_metrics.json` (12/12 PASS across all 6 scenarios, `avgTime = 5.7314 s`, `avgJoint = 9.9320 rad`, `avgPath = 2.0195 m`, `avgCmds = 9.5`), profiling revealed five avoidable inefficiencies:
1. **Rigid 4-stop vertical staging (`Pre-Pick`, `Post-Pick`, `Pre-Place`, `Retract`)**: Each extra move adds `0.15 s` dispatch/settle overhead plus ~0.28 m vertical travel even when direct or single-apex swept trajectories are collision-free.
2. **Sub-maximal `speedScale`**: Vertical approach/descent ran at `0.9` and slip recovery at `0.8`, even though `speedScale = 1.0` is legal per `REC-02` and `docs/API_AND_ROBOT.md`.
3. **Unnecessary J6 twist on rotated modules**: Rotating back to `yaw = 0` when `destination.yawTolerance === null` added unneeded joint radians.
4. **Coarse detour waypoints**: Single-waypoint detours cleared obstacles with excess vertical/lateral margin instead of hugging the safe collision envelope.
5. **Redundant re-align move on `GRIPPER_SLIP_FAULT`**: Re-issuing a linear move after a transient slip when the TCP was already within ~2 mm of the object center wasted an extra command and ~0.25 s.

## 2. Optimization & Hardening Changes Made
- **Direct multi-branch swept planning + bottleneck-joint smoothing** (`candidate/strategies/motionPlanner.js`): Plan directly from `qStart -> qPick` and `qHeld -> qPlace` across up to 4 collision-free IK branches (`planBestBranchPath`), compute rotated AABBs for angled box obstacles (`obs.yaw != 0`), sample inter-obstacle gap heights, tighten the top 3 coarse winning paths with anchor + per-joint coordinate binary search (`safetyMargin >= 0.005 m`), and backstop with a full-azimuth cylindrical Dijkstra roadmap plus a deterministic Mulberry32 bi-directional joint-space RRT-Connect fallback.
- **Command, noise & slip streamlining** (`candidate/controller/missionController.js`): Run all moves at `speedScale = 1.0`, average 25 `getObjectPose` samples under bounded sensor noise, preserve `pickYaw` when `destination.yawTolerance == null`, place at exact `zOffset = 0.0` first, omit post-release retract, and recover from up to 6 `GRIPPER_SLIP_FAULT` attempts directly via `openGripper()` → `closeGripper()`.

## 3. Before vs. After Validation Comparison (0 collisions, 0 violations)

| Scenario | Baseline Time | Optimized Time | Baseline Joint | Optimized Joint | Baseline Path | Optimized Path | Cmds (Base → Opt) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 4.9982 s | **2.8945 s** | 7.4352 rad | **5.8823 rad** | 1.8249 m | **1.3953 m** | 8 → **4** |
| `obstacle_barrier` | 5.5303 s | **3.4266 s** | 10.3432 rad | **7.0501 rad** | 2.0982 m | **1.7014 m** | 9 → **5** |
| `obstacle_pillar_shifted` | 5.5623 s | **3.9464 s** | 11.0562 rad | **8.2386 rad** | 1.8923 m | **1.4127 m** | 9 → **6** |
| `obstacle_inner_block` | 5.5535 s | **4.8991 s** | 10.4987 rad | **8.0506 rad** | 2.1952 m | **1.9880 m** | 9 → **7** |
| `efficiency_corridor` | 6.0398 s | **3.9170 s** | 9.3660 rad | **6.5054 rad** | 1.9935 m | **1.4746 m** | 10 → **6** |
| `soak_test_fault` | 6.7041 s | **4.1531 s** | 10.8927 rad | **7.4238 rad** | 2.1128 m | **1.7431 m** | 12 → **7** |
| **Aggregate** | **5.7314 s** | **3.8728 s (-32.43%)** | **9.9320 rad** | **7.1918 rad (-27.59%)** | **2.0195 m** | **1.6192 m (-19.82%)** | **9.5 → 5.83 (-38.63%)** |

## 4. Adversarial Stress Tests Added (`candidate/experiments/`)
- `custom_dual_corridor.json` — PASS (`4.5933 s`, `dXY=5.36 mm`, 0 collisions)
- `stress_rotated_maze.json` (45° angled wall, 0.90 m pillar, strict `yawTolerance: 0.15`, ±12 mm noise, 2 slips) — PASS (`5.4900 s`, `dXY=8.03 mm`, 0 collisions)
- `stress_overhead_slot.json` (tight 25 cm mid-height window) — PASS (`3.9257 s`, `dXY=0.00 mm`, 0 collisions)
- `stress_wide_swing.json` (wide ±Y quadrants + 0.95 m central tower) — PASS (`4.0697 s`, `dXY=0.00 mm`, 0 collisions)

## 5. Trade-Off Accepted
Tightening transit waypoints toward the straight-line joint midpoint reduces obstacle clearance from ~150 mm down to the enforced `5–6 mm` swept safety margin (plus ~1.2 s wall-clock planning budget per run). On physical hardware with unmodeled joint flex or calibration drift, the safety margin would need to be raised to 15–25 mm; in this deterministic swept-collision simulator, `5–6 mm` passes every public and adversarial scenario with zero collisions and zero violations.
