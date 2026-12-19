// In development, package.json "proxy" forwards /api to the local backend.
// On Vercel the API is served from the same domain. Set REACT_APP_API_URL
// only when the API lives somewhere else.
const BASE = (process.env.REACT_APP_API_URL || "").replace(/\/$/, "");

export async function getHealth() {
  const res = await fetch(`${BASE}/api/health`);
  if (!res.ok) throw new Error("API unavailable");
  return res.json();
}

// extra: optional form fields, e.g. the original file's hash when the
// browser converted it before upload.
export async function analyzeFile(file, extra = {}) {
  const form = new FormData();
  form.append("file", file);
  for (const [k, v] of Object.entries(extra)) {
    if (v !== undefined && v !== null) form.append(k, String(v));
  }

  let res;
  try {
    res = await fetch(`${BASE}/api/analyze`, { method: "POST", body: form });
  } catch {
    throw new Error("Could not reach the analysis server. Is the backend running?");
  }

  if (!res.ok) {
    let message = `Analysis failed (HTTP ${res.status}).`;
    try {
      const body = await res.json();
      if (body.detail) message = body.detail;
    } catch {
      if (res.status === 413) message = "The file is too large for the server.";
    }
    throw new Error(message);
  }
  return res.json();
}
