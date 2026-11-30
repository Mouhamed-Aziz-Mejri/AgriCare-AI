// Last scans are kept only on this device (localStorage). No images are sent anywhere besides the analysis request.
const KEY = "agricare-history";

export function loadHistory() {
  try { return JSON.parse(localStorage.getItem(KEY) || "[]"); } catch { return []; }
}
export function saveScan(entry) {
  const next = [entry, ...loadHistory()].slice(0, 5);
  try { localStorage.setItem(KEY, JSON.stringify(next)); } catch { /* storage full / private mode */ }
  return next;
}
export function clearHistory() {
  try { localStorage.removeItem(KEY); } catch { /* ignore */ }
  return [];
}
