const API = import.meta.env.VITE_API_URL || "http://localhost:8000";

export class ApiError extends Error {
  constructor(code) { super(code); this.code = code; }
}

/** Sends the (already resized) leaf photo to the FastAPI backend. */
export async function predict(blob, lang) {
  const body = new FormData();
  body.append("file", blob, "leaf.jpg");
  let res;
  try {
    res = await fetch(`${API}/predict?lang=${lang}`, { method: "POST", body });
  } catch {
    throw new ApiError("network");
  }
  if (res.status === 413) throw new ApiError("tooBig");
  if (res.status === 400) throw new ApiError("badFile");
  if (!res.ok) throw new ApiError("generic");
  return res.json();
}
