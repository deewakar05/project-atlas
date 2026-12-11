const JOINT_MAX_VEL = [2.2, 2.0, 2.4, 3.2, 3.2, 4.0];
const JOINT_LIMITS = [
  [-2.967, 2.967],
  [-1.745, 2.094],
  [-2.269, 2.094],
  [-3.142, 3.142],
  [-2.094, 2.094],
  [-3.142, 3.142],
];
const MOVE_OVERHEAD_S = 0.15;

export function estimateMoveTime(qFrom, qTo, speedScale = 1.0) {
  let maxTime = 0;
  for (let i = 0; i < 6; i++) {
    const dt = Math.abs(qTo[i] - qFrom[i]) / (JOINT_MAX_VEL[i] * speedScale);
    if (dt > maxTime) maxTime = dt;
  }
  return MOVE_OVERHEAD_S + maxTime;
}

export function estimateJointTravel(qFrom, qTo) {
  let sum = 0;
  for (let i = 0; i < 6; i++) {
    sum += Math.abs(qTo[i] - qFrom[i]);
  }
  return sum;
}

export function estimatePathCost(jointPath, speedScale = 1.0) {
  let time = 0;
  let travel = 0;
  for (let i = 0; i < jointPath.length - 1; i++) {
    time += estimateMoveTime(jointPath[i], jointPath[i + 1], speedScale);
    travel += estimateJointTravel(jointPath[i], jointPath[i + 1]);
  }
  return time + 0.025 * travel;
}

export function isSegmentSafe(tools, fromJoints, toJoints, safetyMargin = 0.006) {
  const res = tools.checkCollision({ fromJoints, toJoints }, { safetyMargin });
  return Boolean(res.ok && res.data && !res.data.colliding);
}

export function isConfigSafe(tools, joints, safetyMargin = 0.006) {
  const res = tools.checkCollision(joints, { safetyMargin });
  return Boolean(res.ok && res.data && !res.data.colliding);
}

export function solveAllSafeIK(tools, position, yaw, seedJoints, safetyMargin = 0.006) {
  const ik = tools.solveIK({ position, yaw }, { seedJoints });
  if (!ik.ok || !ik.data) return [];
  const raw = Array.isArray(ik.data.allSolutions) && ik.data.allSolutions.length > 0
    ? ik.data.allSolutions
    : [ik.data.joints];

  const valid = [];
  for (const sol of raw) {
    const q = Array.isArray(sol) ? sol : sol?.joints;
    if (Array.isArray(q) && q.length === 6 && isConfigSafe(tools, q, safetyMargin)) {
      valid.push(q);
    }
  }
  return valid;
}

export function solveSafeIK(tools, position, yaw, seedJoints, safetyMargin = 0.006) {
  const valid = solveAllSafeIK(tools, position, yaw, seedJoints, safetyMargin);
  return valid.length > 0 ? valid[0] : null;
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
  const yaw = obs.yaw ?? 0;
  const c = Math.abs(Math.cos(yaw));
  const s = Math.abs(Math.sin(yaw));
  const hx = (sx / 2) * c + (sy / 2) * s;
  const hy = (sx / 2) * s + (sy / 2) * c;
  return {
    xMin: x - hx,
    xMax: x + hx,
    yMin: y - hy,
    yMax: y + hy,
    zMin: z - sz / 2,
    zMax: z + sz / 2,
  };
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function lerpJoints(qA, qB, t) {
  const out = new Array(6);
  for (let i = 0; i < 6; i++) {
    out[i] = qA[i] + (qB[i] - qA[i]) * t;
  }
  return out;
}

function refineMidpoint(tools, qStart, qMid, qGoal, speedScale, safetyMargin, iterations = 7) {
  let best = [...qMid];
  let bestCost = estimatePathCost([qStart, best, qGoal], speedScale);

  for (const anchorT of [0.5, 0.35, 0.65]) {
    const qAnchor = lerpJoints(qStart, qGoal, anchorT);
    let lo = 0.0;
    let hi = 1.0;
    let curBest = best;

    for (let iter = 0; iter < iterations; iter++) {
      const alpha = (lo + hi) * 0.5;
      const qCand = lerpJoints(best, qAnchor, alpha);
      if (
        isConfigSafe(tools, qCand, safetyMargin) &&
        isSegmentSafe(tools, qStart, qCand, safetyMargin) &&
        isSegmentSafe(tools, qCand, qGoal, safetyMargin)
      ) {
        curBest = qCand;
        lo = alpha;
      } else {
        hi = alpha;
      }
    }

    const candCost = estimatePathCost([qStart, curBest, qGoal], speedScale);
    if (candCost < bestCost) {
      best = curBest;
      bestCost = candCost;
    }
  }

  // Per-joint bottleneck coordinate tightening
  for (let i = 0; i < 6; i++) {
    const targetVal = 0.5 * (qStart[i] + qGoal[i]);
    if (Math.abs(best[i] - targetVal) < 0.02) continue;
    let lo = 0.0;
    let hi = 1.0;
    let bestVal = best[i];
    for (let iter = 0; iter < 5; iter++) {
      const alpha = (lo + hi) * 0.5;
      const qCand = [...best];
      qCand[i] = best[i] + (targetVal - best[i]) * alpha;
      if (
        isConfigSafe(tools, qCand, safetyMargin) &&
        isSegmentSafe(tools, qStart, qCand, safetyMargin) &&
        isSegmentSafe(tools, qCand, qGoal, safetyMargin)
      ) {
        bestVal = qCand[i];
        lo = alpha;
      } else {
        hi = alpha;
      }
    }
    best[i] = bestVal;
  }

  return best;
}

function tightenPath(tools, path, speedScale, safetyMargin) {
  if (path.length <= 2) return path;
  const out = path.map((q) => [...q]);
  for (let pass = 0; pass < 2; pass++) {
    for (let i = 1; i < out.length - 1; i++) {
      out[i] = refineMidpoint(tools, out[i - 1], out[i], out[i + 1], speedScale, safetyMargin, 6);
    }
  }
  return shortcutPath(tools, out, safetyMargin);
}

function generateCandidateWaypoints(env, startPos, goalPos) {
  const ws = env.workspace;
  const xLo = ws.xMin + 0.08;
  const xHi = ws.xMax - 0.08;
  const yLo = ws.yMin + 0.08;
  const yHi = ws.yMax - 0.08;
  const zLo = Math.max(ws.zMin + 0.12, 0.14);
  const zHi = ws.zMax - 0.08;

  const mx = (startPos[0] + goalPos[0]) / 2;
  const my = (startPos[1] + goalPos[1]) / 2;
  const obstacles = env.obstacles || [];
  const bounds = obstacles.map(getObstacleBounds);

  const zCandidates = new Set([0.18, 0.24, 0.30, 0.36, 0.42, 0.48, 0.56, 0.64, 0.74]);
  for (const b of bounds) {
    zCandidates.add(Number(clamp(b.zMax + 0.10, zLo, zHi).toFixed(3)));
    zCandidates.add(Number(clamp(b.zMax + 0.16, zLo, zHi).toFixed(3)));
    zCandidates.add(Number(clamp(b.zMax + 0.22, zLo, zHi).toFixed(3)));
  }

  for (let i = 0; i < bounds.length; i++) {
    for (let j = i + 1; j < bounds.length; j++) {
      const low = bounds[i].zMax < bounds[j].zMin ? bounds[i] : bounds[j];
      const high = bounds[i].zMax < bounds[j].zMin ? bounds[j] : bounds[i];
      if (high.zMin - low.zMax > 0.12) {
        const zGapMid = (low.zMax + high.zMin) * 0.5;
        zCandidates.add(Number(clamp(zGapMid, zLo, zHi).toFixed(3)));
        zCandidates.add(Number(clamp(zGapMid - 0.05, zLo, zHi).toFixed(3)));
        zCandidates.add(Number(clamp(zGapMid + 0.05, zLo, zHi).toFixed(3)));
      }
    }
  }

  const singleWaypoints = [];
  const pairWaypoints = [];

  const uniqueZ = [...zCandidates].filter((z) => z >= zLo && z <= zHi);
  const xGrid = [0.20, 0.28, 0.36, mx, 0.54, 0.64, 0.70].map((x) => clamp(x, xLo, xHi));
  const uniqueX = [...new Set(xGrid.map((x) => Number(x.toFixed(3))))];
  const yOffsets = [my, clamp(startPos[1] * 0.5, yLo, yHi), clamp(goalPos[1] * 0.5, yLo, yHi)];
  const uniqueY = [...new Set(yOffsets.map((y) => Number(y.toFixed(3))))];

  for (const x of uniqueX) {
    for (const z of uniqueZ) {
      singleWaypoints.push([x, clamp(my, yLo, yHi), z]);
    }
  }
  for (const y of uniqueY) {
    if (Math.abs(y - my) < 0.05) continue;
    for (const x of [0.26, mx, 0.58]) {
      for (const z of [0.28, 0.44, 0.62]) {
        singleWaypoints.push([clamp(x, xLo, xHi), y, clamp(z, zLo, zHi)]);
      }
    }
  }

  // Lift-over pairs at start/goal XY (handles walled stations / overhangs)
  for (const zLift of [0.24, 0.40, 0.58, 0.74]) {
    const zc = clamp(zLift, zLo, zHi);
    pairWaypoints.push([
      [clamp(startPos[0], xLo, xHi), clamp(startPos[1], yLo, yHi), zc],
      [clamp(goalPos[0], xLo, xHi), clamp(goalPos[1], yLo, yHi), zc],
    ]);
  }

  for (const b of bounds) {
    const pad = 0.11;
    const xInner = clamp(b.xMin - pad, xLo, xHi);
    const xOuter = clamp(b.xMax + pad, xLo, xHi);
    const yMid = clamp((b.yMin + b.yMax) / 2, yLo, yHi);
    const yLeft = clamp(b.yMax + pad, yLo, yHi);
    const yRight = clamp(b.yMin - pad, yLo, yHi);
    const zOver = clamp(b.zMax + 0.14, zLo, zHi);

    for (const z of [0.22, 0.36, 0.50, zOver]) {
      singleWaypoints.push([xInner, yMid, z]);
      singleWaypoints.push([xOuter, yMid, z]);
      singleWaypoints.push([clamp((b.xMin + b.xMax) / 2, xLo, xHi), yLeft, z]);
      singleWaypoints.push([clamp((b.xMin + b.xMax) / 2, xLo, xHi), yRight, z]);
      pairWaypoints.push([
        [xInner, clamp(startPos[1] * 0.55, yLo, yHi), z],
        [xInner, clamp(goalPos[1] * 0.55, yLo, yHi), z],
      ]);
      pairWaypoints.push([
        [xOuter, clamp(startPos[1] * 0.55, yLo, yHi), z],
        [xOuter, clamp(goalPos[1] * 0.55, yLo, yHi), z],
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

  // Add vertical approach/lift anchors above start and goal
  for (const dz of [0.12, 0.24, 0.40]) {
    const pS = [startFk[0], startFk[1], clamp(startFk[2] + dz, ws.zMin + 0.12, ws.zMax - 0.08)];
    const qS = solveSafeIK(tools, pS, yawGoal, qStart, safetyMargin);
    if (qS) nodes.push({ q: qS, pos: pS });

    const pG = [goalFk[0], goalFk[1], clamp(goalFk[2] + dz, ws.zMin + 0.12, ws.zMax - 0.08)];
    const qG = solveSafeIK(tools, pG, yawGoal, qGoal, safetyMargin);
    if (qG) nodes.push({ q: qG, pos: pG });
  }

  // Adaptive full-azimuth cylindrical grid covering front AND back quadrants
  const thetaS = Math.atan2(startFk[1], startFk[0]);
  const thetaG = Math.atan2(goalFk[1], goalFk[0]);
  const angleSet = new Set([
    -2.6, -2.0, -1.45, -1.05, -0.7, -0.35, 0.0, 0.35, 0.7, 1.05, 1.45, 2.0, 2.6,
    Number(thetaS.toFixed(2)),
    Number(thetaG.toFixed(2)),
    Number(((thetaS + thetaG) * 0.5).toFixed(2)),
  ]);

  const radii = [0.22, 0.34, 0.48, 0.62];
  const heights = [0.18, 0.34, 0.50, 0.68, 0.84];

  for (const r of radii) {
    for (const a of angleSet) {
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
      const cost = estimatePathCost([nodes[u].q, nodes[v].q], speedScale);
      if (v === 1 || cost < 1.35) {
        neighbors.push({ v, cost });
      }
    }
    neighbors.sort((a, b) => a.cost - b.cost);

    const limit = Math.min(neighbors.length, 16);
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
  return tightenPath(tools, shortcutPath(tools, path, safetyMargin), speedScale, safetyMargin);
}

// Deterministic Mulberry32 PRNG for reproducible joint-space RRT-Connect fallback
function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function jointDistSq(qA, qB) {
  let s = 0;
  for (let i = 0; i < 6; i++) {
    const d = qA[i] - qB[i];
    s += d * d;
  }
  return s;
}

function steerJoints(qFrom, qTo, maxStep = 0.55) {
  const dist = Math.sqrt(jointDistSq(qFrom, qTo));
  if (dist <= maxStep) return [...qTo];
  const ratio = maxStep / dist;
  return lerpJoints(qFrom, qTo, ratio);
}

function planWithDeterministicRRTConnect(tools, qStart, qGoal, speedScale, safetyMargin, maxIters = 180) {
  const rand = mulberry32(1337);
  let treeA = [{ q: qStart, parent: -1 }];
  let treeB = [{ q: qGoal, parent: -1 }];
  let swapped = false;

  const findNearest = (tree, qTarget) => {
    let bestIdx = 0;
    let bestD = Infinity;
    for (let i = 0; i < tree.length; i++) {
      const d = jointDistSq(tree[i].q, qTarget);
      if (d < bestD) {
        bestD = d;
        bestIdx = i;
      }
    }
    return bestIdx;
  };

  const reconstruct = (tree, idx) => {
    const out = [];
    for (let cur = idx; cur !== -1; cur = tree[cur].parent) {
      out.push(tree[cur].q);
    }
    out.reverse();
    return out;
  };

  for (let iter = 0; iter < maxIters; iter++) {
    const qRand = new Array(6);
    if (iter % 5 === 0) {
      for (let j = 0; j < 6; j++) {
        qRand[j] = qStart[j] + (qGoal[j] - qStart[j]) * rand() + (rand() - 0.5) * 0.9;
        qRand[j] = clamp(qRand[j], JOINT_LIMITS[j][0], JOINT_LIMITS[j][1]);
      }
    } else {
      for (let j = 0; j < 6; j++) {
        const [lo, hi] = JOINT_LIMITS[j];
        qRand[j] = lo + (hi - lo) * rand();
      }
    }

    const nearA = findNearest(treeA, qRand);
    const qNew = steerJoints(treeA[nearA].q, qRand, 0.6);
    if (!isConfigSafe(tools, qNew, safetyMargin) || !isSegmentSafe(tools, treeA[nearA].q, qNew, safetyMargin)) {
      continue;
    }
    const newIdxA = treeA.length;
    treeA.push({ q: qNew, parent: nearA });

    const nearB = findNearest(treeB, qNew);
    if (isSegmentSafe(tools, treeB[nearB].q, qNew, safetyMargin)) {
      const pathA = reconstruct(treeA, newIdxA);
      const pathB = reconstruct(treeB, nearB).reverse();
      const combined = swapped
        ? [...pathB.reverse(), ...pathA.reverse()]
        : [...pathA, ...pathB];
      return tightenPath(tools, shortcutPath(tools, combined, safetyMargin), speedScale, safetyMargin);
    }

    const qStepB = steerJoints(treeB[nearB].q, qNew, 0.6);
    if (isConfigSafe(tools, qStepB, safetyMargin) && isSegmentSafe(tools, treeB[nearB].q, qStepB, safetyMargin)) {
      treeB.push({ q: qStepB, parent: nearB });
    }

    const tmp = treeA;
    treeA = treeB;
    treeB = tmp;
    swapped = !swapped;
  }

  return null;
}

export function planJointPath(tools, env, qStart, qGoal, yawGoal, speedScale = 1.0, safetyMargin = 0.006) {
  if (isSegmentSafe(tools, qStart, qGoal, safetyMargin)) {
    return [qStart, qGoal];
  }

  const startPos = tools.computeFK(qStart).data.tcp.position;
  const goalPos = tools.computeFK(qGoal).data.tcp.position;
  const { singleWaypoints, pairWaypoints } = generateCandidateWaypoints(env, startPos, goalPos);

  const coarseWinners = [];
  let bestRawCost = Infinity;

  for (const wp of singleWaypoints) {
    const qBranches = solveAllSafeIK(tools, wp, yawGoal, qStart, safetyMargin);
    for (const qMid of qBranches.slice(0, 2)) {
      const rawCost = estimatePathCost([qStart, qMid, qGoal], speedScale);
      if (rawCost >= bestRawCost * 1.25) continue;
      if (
        isSegmentSafe(tools, qStart, qMid, safetyMargin) &&
        isSegmentSafe(tools, qMid, qGoal, safetyMargin)
      ) {
        if (rawCost < bestRawCost) bestRawCost = rawCost;
        coarseWinners.push({ qMid, rawCost });
        break;
      }
    }
  }

  if (coarseWinners.length > 0) {
    coarseWinners.sort((a, b) => a.rawCost - b.rawCost);
    let bestPath = null;
    let bestCost = Infinity;
    for (const { qMid } of coarseWinners.slice(0, 3)) {
      const refined = refineMidpoint(tools, qStart, qMid, qGoal, speedScale, safetyMargin, 7);
      const candPath = [qStart, refined, qGoal];
      const cost = estimatePathCost(candPath, speedScale);
      if (cost < bestCost) {
        bestCost = cost;
        bestPath = candPath;
      }
    }
    if (bestPath) return bestPath;
  }

  let bestPath = null;
  let bestCost = Infinity;

  for (const [wp1, wp2] of pairWaypoints) {
    const q1 = solveSafeIK(tools, wp1, yawGoal, qStart, safetyMargin);
    if (!q1) continue;
    const q2 = solveSafeIK(tools, wp2, yawGoal, q1, safetyMargin);
    if (!q2) continue;
    const rawCost = estimatePathCost([qStart, q1, q2, qGoal], speedScale);
    if (rawCost >= bestCost * 1.25) continue;
    if (
      isSegmentSafe(tools, qStart, q1, safetyMargin) &&
      isSegmentSafe(tools, q1, q2, safetyMargin) &&
      isSegmentSafe(tools, q2, qGoal, safetyMargin)
    ) {
      const candPath = tightenPath(tools, shortcutPath(tools, [qStart, q1, q2, qGoal], safetyMargin), speedScale, safetyMargin);
      const cost = estimatePathCost(candPath, speedScale);
      if (cost < bestCost) {
        bestCost = cost;
        bestPath = candPath;
      }
    }
  }

  if (bestPath) {
    return bestPath;
  }

  const roadmapPath = planWithRoadmap(tools, env, qStart, qGoal, yawGoal, speedScale, safetyMargin);
  if (roadmapPath) {
    return roadmapPath;
  }

  const rrtPath = planWithDeterministicRRTConnect(tools, qStart, qGoal, speedScale, safetyMargin);
  if (rrtPath) {
    return rrtPath;
  }

  if (safetyMargin > 0.002) {
    return planJointPath(tools, env, qStart, qGoal, yawGoal, speedScale, 0.002);
  }

  throw new Error('Unable to find collision-free path between start and goal configurations.');
}

export function planBestBranchPath(tools, env, qStart, goalPos, yawGoal, speedScale = 1.0, safetyMargin = 0.006) {
  let branches = solveAllSafeIK(tools, goalPos, yawGoal, qStart, safetyMargin);
  let marginUsed = safetyMargin;
  if (branches.length === 0 && safetyMargin > 0.002) {
    marginUsed = 0.002;
    branches = solveAllSafeIK(tools, goalPos, yawGoal, qStart, marginUsed);
  }
  if (branches.length === 0) {
    throw new Error(`No collision-free IK branch found for target [${goalPos.join(', ')}]`);
  }

  let bestPath = null;
  let bestCost = Infinity;

  for (const qGoal of branches.slice(0, 4)) {
    try {
      const path = planJointPath(tools, env, qStart, qGoal, yawGoal, speedScale, marginUsed);
      const cost = estimatePathCost(path, speedScale);
      if (cost < bestCost) {
        bestCost = cost;
        bestPath = path;
      }
    } catch {
      // Try next IK branch
    }
  }

  if (!bestPath) {
    throw new Error(`Unable to plan collision-free path to [${goalPos.join(', ')}]`);
  }
  return bestPath;
}
