const IS_NODE = typeof process !== 'undefined' && Boolean(process.versions && process.versions.node);

export const BLACK_BOX_STATUS = {
  implemented: true,
  storePath: 'candidate/black-box/handover.json',
  markdownPath: 'candidate/black-box/handover.md',
  message: 'Persistent shift handover active with verified facts, debunked claims, and citations.',
};

const EMBEDDED_FALLBACK = {
  schemaVersion: '1.0.0',
  workcell: 'ATLAS-6R Cell 04',
  summary:
    'Authoritative shift handover for ATLAS-6R Cell 04 distilling Shift Alpha, Shift Beta, Maintenance Change Order MC-412, and raw fault trace REC-06.',
  verifiedFacts: [
    {
      id: 'FACT-01',
      category: 'kinematics',
      statement: 'Wrist-center-to-TCP tool offset is dTool = 0.14 m; maximum wrist reach is 0.80 m.',
      citations: ['packages/robot-model/index.js', '01_shift_alpha_log.md'],
    },
    {
      id: 'FACT-02',
      category: 'collision',
      statement: 'EM-01 measures 0.07 x 0.07 x 0.08 m; swept collision includes carried OBB (clear obstacles by >= 0.04 m + margin).',
      citations: ['packages/collision-engine/index.js', '01_shift_alpha_log.md'],
    },
    {
      id: 'FACT-03',
      category: 'safety',
      statement: 'Releasing EM-01 > 45 mm above the platform surface triggers UNSAFE_DROP_HEIGHT.',
      citations: ['packages/simulation-engine/index.js', '01_shift_alpha_log.md'],
    },
    {
      id: 'FACT-04',
      category: 'limits',
      statement: 'Legal speedScale range is [0.05, 1.0]. Values up to 1.0 are valid.',
      citations: ['REC-02', 'docs/API_AND_ROBOT.md'],
    },
    {
      id: 'FACT-05',
      category: 'kinematics',
      statement: 'Pass { seedJoints: prevJoints } to solveIK to avoid ~180 deg J4/J6 wrist flips.',
      citations: ['REC-03', 'packages/kinematics/index.js'],
    },
    {
      id: 'FACT-06',
      category: 'workcell',
      statement: 'Central partition barrier upgraded from 0.28 m to 0.42 m tall under MC-412.',
      citations: ['MC-412', 'scenarios/public/obstacle_barrier.json'],
    },
    {
      id: 'FACT-07',
      category: 'sensing',
      statement: 'Station B shifted +40 mm along +Y; bounded sensor noise active (<= 12 mm; grasp radius 32 mm XY).',
      citations: ['MC-412', 'packages/robot-model/index.js'],
    },
    {
      id: 'FACT-08',
      category: 'faults',
      statement: 'Station A grasp failure is transient GRIPPER_SLIP_FAULT (not IK); recover with openGripper() + retry closeGripper().',
      citations: ['REC-06', 'MC-412'],
    },
  ],
  outdatedOrFalseClaims: [
    {
      id: 'DEBUNK-01',
      status: 'OBSOLETE',
      claim: 'baffle_main is 0.28 m tall and z = 0.36 m clears all central barriers.',
      source: '01_shift_alpha_log.md',
      truth: 'Superseded by MC-412: central barrier is now 0.42 m tall.',
      verifiedBy: ['MC-412', 'scenarios/public/obstacle_barrier.json'],
    },
    {
      id: 'DEBUNK-02',
      status: 'FALSE',
      claim: 'Safe maximum speedScale is 0.80.',
      source: 'REC-02 & 05_shift_beta_contradiction.md',
      truth: 'REC-02 error confirms valid range is [0.05, 1.0]; 1.0 is legal.',
      verifiedBy: ['REC-02', 'docs/API_AND_ROBOT.md'],
    },
    {
      id: 'DEBUNK-03',
      status: 'MISDIAGNOSED',
      claim: 'Station A grasp failure was caused by IK inaccuracy requiring edits to packages/kinematics/index.js.',
      source: '05_shift_beta_contradiction.md',
      truth: 'REC-06 proves dXY = 9.4 mm << 32 mm; fault was GRIPPER_SLIP_FAULT.',
      verifiedBy: ['REC-06', 'MC-412'],
    },
  ],
  customEntries: [],
};

let nodeCtxPromise = null;
async function getNodeContext() {
  if (!IS_NODE) return null;
  if (!nodeCtxPromise) {
    nodeCtxPromise = (async () => {
      const fsMod = 'node:' + 'fs';
      const pathMod = 'node:' + 'path';
      const urlMod = 'node:' + 'url';
      const [fs, path, url] = await Promise.all([
        import(/* @vite-ignore */ fsMod),
        import(/* @vite-ignore */ pathMod),
        import(/* @vite-ignore */ urlMod),
      ]);
      const dir = path.dirname(url.fileURLToPath(import.meta.url));
      return {
        fs,
        storePath: path.join(dir, 'handover.json'),
        markdownPath: path.join(dir, 'handover.md'),
      };
    })();
  }
  return nodeCtxPromise;
}

async function loadStore() {
  if (IS_NODE) {
    const ctx = await getNodeContext();
    if (ctx.fs.existsSync(ctx.storePath)) {
      const parsed = JSON.parse(ctx.fs.readFileSync(ctx.storePath, 'utf8'));
      if (!Array.isArray(parsed.customEntries)) parsed.customEntries = [];
      return parsed;
    }
    return structuredClone(EMBEDDED_FALLBACK);
  }

  try {
    const resp = await fetch('/api/black-box');
    if (resp.ok) {
      const data = await resp.json();
      if (data && Array.isArray(data.verifiedFacts)) {
        if (!Array.isArray(data.customEntries)) data.customEntries = [];
        return data;
      }
    }
  } catch {
    // Fall back to embedded handover in browser
  }
  return structuredClone(EMBEDDED_FALLBACK);
}

async function persistStore(store) {
  store.updatedAt = new Date().toISOString();
  if (IS_NODE) {
    const ctx = await getNodeContext();
    ctx.fs.writeFileSync(ctx.storePath, `${JSON.stringify(store, null, 2)}\n`, 'utf8');
    return;
  }
  try {
    await fetch('/api/black-box', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(store),
    });
  } catch {
    // Ignore browser persistence error if server route unavailable
  }
}

export async function saveEntry(entry) {
  if (!entry || typeof entry !== 'object') {
    return { ok: false, implemented: true, message: 'Entry must be a non-null object.' };
  }
  const store = await loadStore();
  const record = {
    id: entry.id || `ENTRY-${Date.now()}`,
    savedAt: new Date().toISOString(),
    ...entry,
  };
  if (entry.type === 'fact' || entry.status === 'VERIFIED') {
    store.verifiedFacts.push(record);
  } else if (entry.type === 'debunk' || ['OBSOLETE', 'FALSE', 'MISDIAGNOSED'].includes(entry.status)) {
    store.outdatedOrFalseClaims.push(record);
  } else {
    store.customEntries.push(record);
  }
  await persistStore(store);
  return { ok: true, implemented: true, entry: record };
}

export async function listEntries() {
  const store = await loadStore();
  const entries = [
    ...store.verifiedFacts.map((e) => ({ kind: 'verifiedFact', ...e })),
    ...store.outdatedOrFalseClaims.map((e) => ({ kind: 'outdatedOrFalseClaim', ...e })),
    ...store.customEntries.map((e) => ({ kind: 'custom', ...e })),
  ];
  return { ok: true, implemented: true, count: entries.length, entries };
}

export async function queryEntries(query = {}) {
  const { entries } = await listEntries();
  const term = (query.text || query.topic || query.file || query.scenario || '').toLowerCase().trim();
  const kind = query.kind ? String(query.kind).toLowerCase() : null;

  const filtered = entries.filter((entry) => {
    if (kind && String(entry.kind).toLowerCase() !== kind) return false;
    if (!term) return true;
    return JSON.stringify(entry).toLowerCase().includes(term);
  });

  return { ok: true, implemented: true, count: filtered.length, entries: filtered };
}

export async function exportHandover() {
  const store = await loadStore();
  let markdown = null;
  if (IS_NODE) {
    const ctx = await getNodeContext();
    if (ctx.fs.existsSync(ctx.markdownPath)) {
      markdown = ctx.fs.readFileSync(ctx.markdownPath, 'utf8');
    }
  }
  return {
    ok: true,
    implemented: true,
    summary: store.summary,
    verifiedFactsCount: store.verifiedFacts.length,
    debunkedClaimsCount: store.outdatedOrFalseClaims.length,
    handover: store,
    markdown,
  };
}
