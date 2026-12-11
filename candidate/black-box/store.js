import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const STORE_PATH = path.join(__dirname, 'handover.json');
const MARKDOWN_PATH = path.join(__dirname, 'handover.md');

export const BLACK_BOX_STATUS = {
  implemented: true,
  storePath: 'candidate/black-box/handover.json',
  markdownPath: 'candidate/black-box/handover.md',
  message: 'Persistent shift handover active with verified facts, debunked claims, and citations.',
};

function loadStore() {
  if (!fs.existsSync(STORE_PATH)) {
    return {
      schemaVersion: '1.0.0',
      workcell: 'ATLAS-6R Cell 04',
      updatedAt: new Date().toISOString(),
      summary: '',
      verifiedFacts: [],
      outdatedOrFalseClaims: [],
      workcellChanges: [],
      keyFiles: [],
      nextActions: [],
      customEntries: [],
    };
  }
  const parsed = JSON.parse(fs.readFileSync(STORE_PATH, 'utf8'));
  if (!Array.isArray(parsed.customEntries)) {
    parsed.customEntries = [];
  }
  return parsed;
}

function persistStore(store) {
  store.updatedAt = new Date().toISOString();
  fs.writeFileSync(STORE_PATH, `${JSON.stringify(store, null, 2)}\n`, 'utf8');
}

export async function saveEntry(entry) {
  if (!entry || typeof entry !== 'object') {
    return { ok: false, implemented: true, message: 'Entry must be a non-null object.' };
  }
  const store = loadStore();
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
  persistStore(store);
  return { ok: true, implemented: true, entry: record };
}

export async function listEntries() {
  const store = loadStore();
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
  const store = loadStore();
  const markdown = fs.existsSync(MARKDOWN_PATH)
    ? fs.readFileSync(MARKDOWN_PATH, 'utf8')
    : null;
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
