const API_BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";


async function getJson(path) {
  const response = await fetch(`${API_BASE}${path}`);
  if (!response.ok) {
    throw new Error(`${response.status} ${response.statusText}`);
  }
  return response.json();
}


export const api = {
  health: () => getJson("/health"),
  sensors: () => getJson("/sensors"),
  predictions: () => getJson("/predictions"),
  alerts: () => getJson("/alerts"),
  metrics: () => getJson("/metrics"),
};