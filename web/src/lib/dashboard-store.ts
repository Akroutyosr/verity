import type { DashboardResponse, DashboardSpec } from "./api-schema";

export type StoredDashboard = {
  id: string;
  spec: DashboardSpec;
  contract_version: string;
  notes: string[];
  question?: string;
  createdAt: string;
};

const STORAGE_PREFIX = "verity:dashboard:";
const memoryStore = new Map<string, StoredDashboard>();

export function saveDashboard(response: DashboardResponse, question?: string): StoredDashboard {
  const id =
    typeof globalThis.crypto !== "undefined" && typeof globalThis.crypto.randomUUID === "function"
      ? globalThis.crypto.randomUUID()
      : `dash-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;

  const entry: StoredDashboard = {
    id,
    spec: response.spec,
    contract_version: response.contract_version,
    notes: response.notes,
    ...(question ? { question } : {}),
    createdAt: new Date().toISOString(),
  };

  memoryStore.set(id, entry);
  try {
    globalThis.sessionStorage?.setItem(`${STORAGE_PREFIX}${id}`, JSON.stringify(entry));
  } catch {
    // Ignore storage quota or SSR errors; in-memory copy remains available.
  }

  return entry;
}

export function getDashboard(id: string): StoredDashboard | null {
  const inMemory = memoryStore.get(id);
  if (inMemory) return inMemory;

  try {
    const raw = globalThis.sessionStorage?.getItem(`${STORAGE_PREFIX}${id}`);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as StoredDashboard;
    if (!parsed?.spec) return null;
    memoryStore.set(id, parsed);
    return parsed;
  } catch {
    return null;
  }
}

export function clearDashboardStore(): void {
  memoryStore.clear();
  try {
    if (!globalThis.sessionStorage) return;
    const keys: string[] = [];
    for (let i = 0; i < globalThis.sessionStorage.length; i += 1) {
      const key = globalThis.sessionStorage.key(i);
      if (key?.startsWith(STORAGE_PREFIX)) keys.push(key);
    }
    for (const key of keys) {
      globalThis.sessionStorage.removeItem(key);
    }
  } catch {
    // Ignore storage errors.
  }
}
