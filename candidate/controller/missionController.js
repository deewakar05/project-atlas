import {
  isSegmentSafe,
  planBestBranchPath,
  solveSafeIK,
} from '../strategies/motionPlanner.js';

function averageObjectPose(tools, objectId, samples = 25) {
  let sx = 0;
  let sy = 0;
  let sz = 0;
  let sCos = 0;
  let sSin = 0;
  let last = null;

  for (let i = 0; i < samples; i++) {
    const res = tools.getObjectPose(objectId);
    if (!res.ok) {
      throw new Error(`getObjectPose(${objectId}) failed: ${res.code} ${res.message}`);
    }
    last = res.data;
    sx += last.position[0];
    sy += last.position[1];
    sz += last.position[2];
    const yaw = last.yaw ?? 0;
    sCos += Math.cos(yaw);
    sSin += Math.sin(yaw);
  }

  return {
    ...last,
    position: [sx / samples, sy / samples, sz / samples],
    yaw: Math.atan2(sSin / samples, sCos / samples),
  };
}

function executeJointPath(tools, path, speedScale, traceWaypoints) {
  for (let i = 1; i < path.length; i++) {
    const fk = tools.computeFK(path[i]);
    if (fk.ok && fk.data?.tcp?.position) {
      traceWaypoints.push(fk.data.tcp.position);
    }
    const moveRes = tools.moveJoints(path[i], { speedScale });
    if (!moveRes.ok) {
      throw new Error(`moveJoints failed at waypoint ${i}: ${moveRes.code} (${moveRes.message})`);
    }
  }
}

function graspWithRecovery(tools, objectId, isNoisy, speedScale, maxAttempts = 6) {
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    const closeRes = tools.closeGripper();
    const grip = tools.inspectGripper().data;
    if (closeRes.ok && grip.holdingObjectId === objectId) {
      return { attempts: attempt, grip };
    }

    tools.openGripper();

    if (closeRes.code !== 'GRIPPER_SLIP_FAULT') {
      const refreshed = isNoisy
        ? averageObjectPose(tools, objectId, 25)
        : tools.getObjectPose(objectId).data;
      const qCur = tools.getJointPositions().data;
      const qRetry = solveSafeIK(tools, refreshed.position, refreshed.yaw ?? 0, qCur, 0.001);
      if (qRetry && isSegmentSafe(tools, qCur, qRetry, 0.001)) {
        tools.moveJoints(qRetry, { speedScale });
      }
    }
  }

  throw new Error(`Failed to grasp ${objectId} after ${maxAttempts} attempts.`);
}

export async function runMission(tools, context = {}) {
  const env = tools.scanEnvironment().data;
  const targetId = env.destination?.targetObjectId ?? env.objects?.[0]?.id;
  if (!targetId) {
    throw new Error('No target object found in environment scan.');
  }

  const isNoisy = Boolean(env.sensorModel?.enabled);
  const obj = isNoisy
    ? averageObjectPose(tools, targetId, 25)
    : tools.getObjectPose(targetId).data;

  const dest = env.destination;
  const objHeight = obj.size?.[2] ?? 0.08;
  const destZ = dest.surfaceZ !== undefined ? dest.surfaceZ + objHeight / 2 : dest.position[2];
  const pickYaw = obj.yaw ?? 0;
  const placeYaw = dest.yawTolerance != null ? (dest.yaw ?? 0) : pickYaw;

  const speedScale = 1.0;
  const traceWaypoints = [tools.getEndEffectorPose().data.position];

  const qStart = tools.getJointPositions().data;
  const pathToPick = planBestBranchPath(tools, env, qStart, obj.position, pickYaw, speedScale, 0.004);
  tools.setPlannedPath(pathToPick.map((q) => tools.computeFK(q).data.tcp.position));
  executeJointPath(tools, pathToPick, speedScale, traceWaypoints);

  const graspInfo = graspWithRecovery(tools, targetId, isNoisy, speedScale);

  const qHeld = tools.getJointPositions().data;
  let pathToPlace = null;
  for (const zOffset of [0.0, 0.002, 0.005]) {
    const placePos = [dest.position[0], dest.position[1], destZ + zOffset];
    try {
      pathToPlace = planBestBranchPath(tools, env, qHeld, placePos, placeYaw, speedScale, 0.005);
      break;
    } catch {
      // Try next release height offset within safe release envelope
    }
  }
  if (!pathToPlace) {
    throw new Error('Unable to plan collision-free delivery path to destination.');
  }

  const fullPreview = [
    ...traceWaypoints,
    ...pathToPlace.slice(1).map((q) => tools.computeFK(q).data.tcp.position),
  ];
  tools.setPlannedPath(fullPreview);

  executeJointPath(tools, pathToPlace, speedScale, traceWaypoints);

  const openRes = tools.openGripper();
  if (!openRes.ok) {
    throw new Error(`openGripper failed: ${openRes.code} (${openRes.message})`);
  }

  return {
    controller: 'atlas-hardened-3d-planner',
    scenarioId: env.scenarioId,
    seed: context.seed ?? env.seed,
    graspAttempts: graspInfo.attempts,
    missionStatus: tools.getMissionStatus().data,
  };
}

export default runMission;
