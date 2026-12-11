import {
  isSegmentSafe,
  planJointPath,
  solveSafeIK,
} from '../strategies/motionPlanner.js';

function averageObjectPose(tools, objectId, samples = 7) {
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

function selectApproachPose(tools, basePos, yaw, seedJoints, dzCandidates = [0.14, 0.18, 0.11, 0.22]) {
  for (const dz of dzCandidates) {
    const pos = [basePos[0], basePos[1], basePos[2] + dz];
    const q = solveSafeIK(tools, pos, yaw, seedJoints, 0.006);
    if (q) {
      return { position: pos, joints: q };
    }
  }
  throw new Error(`No collision-free approach pose found above [${basePos.join(', ')}]`);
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

function moveVerticalSafe(tools, targetPos, yaw, speedScale, traceWaypoints) {
  const qCur = tools.getJointPositions().data;
  const qTarget = solveSafeIK(tools, targetPos, yaw, qCur, 0.002);
  if (!qTarget) {
    throw new Error(`Unreachable or colliding vertical target [${targetPos.join(', ')}]`);
  }

  traceWaypoints.push(targetPos);
  const linRes = tools.moveToPose({ position: targetPos, yaw }, { mode: 'linear', speedScale });
  if (linRes.ok) return;

  if (isSegmentSafe(tools, qCur, qTarget, 0.002)) {
    const jRes = tools.moveJoints(qTarget, { speedScale });
    if (jRes.ok) return;
  }
  throw new Error(`Vertical move failed: ${linRes.code} (${linRes.message})`);
}

function graspWithRecovery(tools, objectId, isNoisy, speedScale, maxAttempts = 4) {
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    const closeRes = tools.closeGripper();
    const grip = tools.inspectGripper().data;
    if (closeRes.ok && grip.holdingObjectId === objectId) {
      return { attempts: attempt, grip };
    }

    tools.openGripper();

    const refreshed = isNoisy
      ? averageObjectPose(tools, objectId, 9)
      : tools.getObjectPose(objectId).data;
    const reAlign = tools.moveToPose(
      { position: refreshed.position, yaw: refreshed.yaw ?? 0 },
      { mode: 'linear', speedScale: Math.min(speedScale, 0.8) }
    );
    if (!reAlign.ok) {
      const qCur = tools.getJointPositions().data;
      const qRetry = solveSafeIK(tools, refreshed.position, refreshed.yaw ?? 0, qCur, 0.001);
      if (qRetry) {
        tools.moveJoints(qRetry, { speedScale: Math.min(speedScale, 0.8) });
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
    ? averageObjectPose(tools, targetId, 9)
    : tools.getObjectPose(targetId).data;

  const dest = env.destination;
  const objHeight = obj.size?.[2] ?? 0.08;
  const destZ = dest.surfaceZ !== undefined ? dest.surfaceZ + objHeight / 2 : dest.position[2];
  const destPos = [dest.position[0], dest.position[1], destZ];
  const pickYaw = obj.yaw ?? 0;
  const placeYaw = dest.yaw ?? 0;

  const transitSpeed = 1.0;
  const approachSpeed = 0.9;
  const traceWaypoints = [tools.getEndEffectorPose().data.position];

  const qStart = tools.getJointPositions().data;
  const prePick = selectApproachPose(tools, obj.position, pickYaw, qStart);
  const pathToPick = planJointPath(tools, env, qStart, prePick.joints, pickYaw, transitSpeed);

  const previewPoints = pathToPick.map((q) => tools.computeFK(q).data.tcp.position);
  tools.setPlannedPath(previewPoints);

  executeJointPath(tools, pathToPick, transitSpeed, traceWaypoints);
  moveVerticalSafe(tools, obj.position, pickYaw, approachSpeed, traceWaypoints);

  const graspInfo = graspWithRecovery(tools, targetId, isNoisy, approachSpeed);

  const qHeld = tools.getJointPositions().data;
  const postPick = selectApproachPose(tools, obj.position, pickYaw, qHeld);
  moveVerticalSafe(tools, postPick.position, pickYaw, approachSpeed, traceWaypoints);

  const qAfterLift = tools.getJointPositions().data;
  const prePlace = selectApproachPose(tools, destPos, placeYaw, qAfterLift);
  const pathToPlace = planJointPath(tools, env, qAfterLift, prePlace.joints, placeYaw, transitSpeed);

  const fullPreview = [
    ...traceWaypoints,
    ...pathToPlace.slice(1).map((q) => tools.computeFK(q).data.tcp.position),
    destPos,
  ];
  tools.setPlannedPath(fullPreview);

  executeJointPath(tools, pathToPlace, transitSpeed, traceWaypoints);

  let placed = false;
  for (const zOffset of [0.002, 0.005, 0.0]) {
    const placeTarget = [destPos[0], destPos[1], destPos[2] + zOffset];
    const qCur = tools.getJointPositions().data;
    const qPlace = solveSafeIK(tools, placeTarget, placeYaw, qCur, 0.001);
    if (qPlace && isSegmentSafe(tools, qCur, qPlace, 0.001)) {
      moveVerticalSafe(tools, placeTarget, placeYaw, approachSpeed, traceWaypoints);
      placed = true;
      break;
    }
  }
  if (!placed) {
    moveVerticalSafe(tools, [destPos[0], destPos[1], destPos[2] + 0.003], placeYaw, approachSpeed, traceWaypoints);
  }

  const openRes = tools.openGripper();
  if (!openRes.ok) {
    throw new Error(`openGripper failed: ${openRes.code} (${openRes.message})`);
  }

  const retractPos = [destPos[0], destPos[1], destPos[2] + 0.14];
  moveVerticalSafe(tools, retractPos, placeYaw, transitSpeed, traceWaypoints);

  return {
    controller: 'atlas-dynamic-3d-planner',
    scenarioId: env.scenarioId,
    seed: context.seed ?? env.seed,
    graspAttempts: graspInfo.attempts,
    missionStatus: tools.getMissionStatus().data,
  };
}

export default runMission;
