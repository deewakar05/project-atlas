const JOINT_MAX_VEL = [2.2, 2.0, 2.4, 3.2, 3.2, 4.0];
const MOVE_OVERHEAD_S = 0.15;

export function estimateMoveTime(qFrom, qTo, speedScale = 1.0) {
  let maxTime = 0;
  for (let i = 0; i < 6; i++) {
    const dt = Math.abs(qTo[i] - qFrom[i]) / (JOINT_MAX_VEL[i] * speedScale);
    if (dt > maxTime) maxTime = dt;
  }
  return MOVE_OVERHEAD_S + maxTime;
}

export function estimatePathTime(jointPath, speedScale = 1.0) {
  let total = 0;
  for (let i = 0; i < jointPath.length - 1; i++) {
    total += estimateMoveTime(jointPath[i], jointPath[i + 1], speedScale);
  }
  return total;
}

export function isSegmentSafe(tools, fromJoints, toJoints, safetyMargin = 0.008) {
  const res = tools.checkCollision({ fromJoints, toJoints }, { safetyMargin });
  return Boolean(res.ok && res.data && !res.data.colliding);
}

export function isConfigSafe(tools, joints, safetyMargin = 0.008) {
  const res = tools.checkCollision(joints, { safetyMargin });
  return Boolean(res.ok && res.data && !res.data.colliding);
}

export function solveSafeIK(tools, position, yaw, seedJoints, safetyMargin = 0.008) {
  const ik = tools.solveIK({ position, yaw }, { seedJoints });
  if (!ik.ok || !ik.data) return null;
  const raw = Array.isArray(ik.data.allSolutions) && ik.data.allSolutions.length > 0
    ? ik.data.allSolutions
    : [ik.data.joints];

  for (const sol of raw) {
    const q = Array.isArray(sol) ? sol : sol?.joints;
    if (Array.isArray(q) && q.length === 6 && isConfigSafe(tools, q, safetyMargin)) {
      return q;
    }
  }
  return null;
}

function getObstacleBounds(obs) {
  const [x, y, z] = obs.position;
  if (obs.type === 'cylinder') {
    const r = obs.radius ?? 0.07;
    const h = obs.height ?? 0.5;
    return {
      xMin: x - r,
      xMax: x + r,
      yMin: y - r,
      yMax: y + r,
      zMin: z - h / 2,
      zMax: z + h / 2,
    };
  }
  const [sx, sy, sz] = obs.size ?? [0.1, 0.1, 0.1];
  return {
    xMin: x - sx / 2,
    xMax: x + sx / 2,
    yMin: y - sy / 2,
    yMax: y + sy / 2,
    zMin: z - sz / 2,
    zMax: z + sz / 2,
  };
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function generateCandidateWaypoints(env, startPos, goalPos) {
  const ws = env.workspace;
  const xLo = ws.xMin + 0.08;
  const xHi = ws.xMax - 0.08;
  const yLo = ws.yMin + 0.08;
  const yHi = ws.yMax - 0.08;
  const zLo = Math.max(ws.zMin + 0.12, 0.16);
  const zHi = ws.zMax - 0.08;

  const mx = (startPos[0] + goalPos[0]) / 2;
  const my = (startPos[1] + goalPos[1]) / 2;
  const obstacles = env.obstacles || [];

  let maxObsTop = 0.25;
  for (const obs of obstacles) {
    const b = getObstacleBounds(obs);
    if (b.zMax > maxObsTop) maxObsTop = b.zMax;
  }

  const singleWaypoints = [];
  const pairWaypoints = [];

  const overHeights = [maxObsTop + 0.13, maxObsTop + 0.19, maxObsTop + 0.25, 0.62, 0.72]
    .map((z) => clamp(z, zLo, zHi));
  const uniqueOverZ = [...new Set(overHeights.map((z) => Number(z.toFixed(3))))];

  for (const z of uniqueOverZ) {
    singleWaypoints.push([clamp(mx, xLo, xHi), clamp(my, yLo, yHi), z]);
    singleWaypoints.push([clamp(mx - 0.10, xLo, xHi), clamp(my, yLo, yHi), z]);
    singleWaypoints.push([clamp(mx + 0.10, xLo, xHi), clamp(my, yLo, yHi), z]);
    pairWaypoints.push([
      [clamp(startPos[0], xLo, xHi), clamp(startPos[1], yLo, yHi), z],
      [clamp(goalPos[0], xLo, xHi), clamp(goalPos[1], yLo, yHi), z],
    ]);
  }

  const detourXs = [0.18, 0.24, 0.30, 0.36, 0.44, 0.56, 0.64, 0.70];
  const detourZs = [0.22, 0.32, 0.44, 0.58, 0.72];
  for (const x of detourXs) {
    for (const z of detourZs) {
      singleWaypoints.push([clamp(x, xLo, xHi), clamp(my, yLo, yHi), clamp(z, zLo, zHi)]);
    }
  }

  for (const obs of obstacles) {
    const b = getObstacleBounds(obs);
    const pad = 0.12;
    const xInner = clamp(b.xMin - pad, xLo, xHi);
    const xOuter = clamp(b.xMax + pad, xLo, xHi);
    const yMid = clamp((b.yMin + b.yMax) / 2, yLo, yHi);
    for (const z of [0.24, 0.36, 0.50, clamp(b.zMax + 0.15, zLo, zHi)]) {
      singleWaypoints.push([xInner, yMid, z]);
      singleWaypoints.push([xOuter, yMid, z]);
      pairWaypoints.push([
        [xInner, clamp(startPos[1] * 0.6, yLo, yHi), z],
        [xInner, clamp(goalPos[1] * 0.6, yLo, yHi), z],
      ]);
      pairWaypoints.push([
        [xOuter, clamp(startPos[1] * 0.6, yLo, yHi), z],
        [xOuter, clamp(goalPos[1] * 0.6, yLo, yHi), z],
      ]);
    }
  }

  return { singleWaypoints, pairWaypoints };
}

function shortcutPath(tools, path, safetyMargin) {
  if (path.length <= 2) return path;
  const result = [path[0]];
  let i = 0;
  while (i < path.length - 1) {
    let furthest = i + 1;
    for (let j = path.length - 1; j > i + 1; j--) {
      if (isSegmentSafe(tools, path[i], path[j], safetyMargin)) {
        furthest = j;
        break;
      }
    }
    result.push(path[furthest]);
    i = furthest;
  }
  return result;
}

function planWithRoadmap(tools, env, qStart, qGoal, yawGoal, speedScale, safetyMargin) {
  const ws = env.workspace;
  const startFk = tools.computeFK(qStart).data.tcp.position;
  const goalFk = tools.computeFK(qGoal).data.tcp.position;

  const nodes = [
    { q: qStart, pos: startFk },
    { q: qGoal, pos: goalFk },
  ];

  const radii = [0.24, 0.36, 0.50, 0.64];
  const angles = [-1.2, -0.75, -0.35, 0.0, 0.35, 0.75, 1.2];
  const heights = [0.22, 0.38, 0.56, 0.74];

  for (const r of radii) {
    for (const a of angles) {
      const x = r * Math.cos(a);
      const y = r * Math.sin(a);
      if (x < ws.xMin + 0.08 || x > ws.xMax - 0.08 || y < ws.yMin + 0.08 || y > ws.yMax - 0.08) {
        continue;
      }
      for (const z of heights) {
        if (z < ws.zMin + 0.12 || z > ws.zMax - 0.08) continue;
        const pos = [x, y, z];
        const q = solveSafeIK(tools, pos, yawGoal, qStart, safetyMargin);
        if (q) {
          nodes.push({ q, pos });
        }
      }
    }
  }

  const n = nodes.length;
  const dist = new Array(n).fill(Infinity);
  const prev = new Array(n).fill(-1);
  const visited = new Array(n).fill(false);
  dist[0] = 0;

  for (let step = 0; step < n; step++) {
    let u = -1;
    let bestD = Infinity;
    for (let i = 0; i < n; i++) {
      if (!visited[i] && dist[i] < bestD) {
        bestD = dist[i];
        u = i;
      }
    }
    if (u === -1 || u === 1) break;
    visited[u] = true;

    const neighbors = [];
    for (let v = 0; v < n; v++) {
      if (visited[v] || v === u) continue;
      const cost = estimateMoveTime(nodes[u].q, nodes[v].q, speedScale);
      if (v === 1 || cost < 1.15) {
        neighbors.push({ v, cost });
      }
    }
    neighbors.sort((a, b) => a.cost - b.cost);

    const limit = Math.min(neighbors.length, 14);
    for (let k = 0; k < limit; k++) {
      const { v, cost } = neighbors[k];
      if (dist[u] + cost >= dist[v]) continue;
      if (isSegmentSafe(tools, nodes[u].q, nodes[v].q, safetyMargin)) {
        dist[v] = dist[u] + cost;
        prev[v] = u;
      }
    }
  }

  if (prev[1] === -1) return null;
  const path = [];
  for (let cur = 1; cur !== -1; cur = prev[cur]) {
    path.push(nodes[cur].q);
  }
  path.reverse();
  return shortcutPath(tools, path, safetyMargin);
}

export function planJointPath(tools, env, qStart, qGoal, yawGoal, speedScale = 1.0, safetyMargin = 0.008) {
  if (isSegmentSafe(tools, qStart, qGoal, safetyMargin)) {
    return [qStart, qGoal];
  }

  const startPos = tools.computeFK(qStart).data.tcp.position;
  const goalPos = tools.computeFK(qGoal).data.tcp.position;
  const { singleWaypoints, pairWaypoints } = generateCandidateWaypoints(env, startPos, goalPos);

  let bestPath = null;
  let bestTime = Infinity;

  for (const wp of singleWaypoints) {
    const qMid = solveSafeIK(tools, wp, yawGoal, qStart, safetyMargin);
    if (!qMid) continue;
    const est = estimateMoveTime(qStart, qMid, speedScale) + estimateMoveTime(qMid, qGoal, speedScale);
    if (est >= bestTime) continue;
    if (
      isSegmentSafe(tools, qStart, qMid, safetyMargin) &&
      isSegmentSafe(tools, qMid, qGoal, safetyMargin)
    ) {
      bestTime = est;
      bestPath = [qStart, qMid, qGoal];
    }
  }

  if (bestPath) {
    return bestPath;
  }

  for (const [wp1, wp2] of pairWaypoints) {
    const q1 = solveSafeIK(tools, wp1, yawGoal, qStart, safetyMargin);
    if (!q1) continue;
    const q2 = solveSafeIK(tools, wp2, yawGoal, q1, safetyMargin);
    if (!q2) continue;
    const est = estimatePathTime([qStart, q1, q2, qGoal], speedScale);
    if (est >= bestTime) continue;
    if (
      isSegmentSafe(tools, qStart, q1, safetyMargin) &&
      isSegmentSafe(tools, q1, q2, safetyMargin) &&
      isSegmentSafe(tools, q2, qGoal, safetyMargin)
    ) {
      bestTime = est;
      bestPath = [qStart, q1, q2, qGoal];
    }
  }

  if (bestPath) {
    return shortcutPath(tools, bestPath, safetyMargin);
  }

  const roadmapPath = planWithRoadmap(tools, env, qStart, qGoal, yawGoal, speedScale, safetyMargin);
  if (roadmapPath) {
    return roadmapPath;
  }

  if (safetyMargin > 0.002) {
    return planJointPath(tools, env, qStart, qGoal, yawGoal, speedScale, 0.002);
  }

  throw new Error('Unable to find collision-free path between start and goal configurations.');
}
