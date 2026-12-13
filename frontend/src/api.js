const API = import.meta.env.VITE_API_URL || "http://localhost:8000";

export class ApiError extends Error {
  constructor(code) { super(code); this.code = code; }
}

/** Sends the (already resized) leaf photo to the FastAPI backend. */
export async function predict(blob, lang, repeatOf = null) {
  const body = new FormData();
  body.append("file", blob, "leaf.jpg");
  let res;
  try {
    const q = `lang=${lang}` + (repeatOf ? `&repeat_of=${repeatOf}` : "");
    res = await fetch(`${API}/predict?${q}`, { method: "POST", body });
  } catch {
    throw new ApiError("network");
  }
  if (res.status === 413) throw new ApiError("tooBig");
  if (res.status === 400) throw new ApiError("badFile");
  if (!res.ok) throw new ApiError("generic");
  return res.json();
}

let classesCache = null;
export async function fetchClasses() {
  if (classesCache) return classesCache;
  try {
    const res = await fetch(`${API}/classes`);
    if (!res.ok) throw new Error();
    classesCache = await res.json();
    return classesCache;
  } catch {
    throw new ApiError("network");
  }
}

/** Farmer feedback. The photo is sent only because the farmer pressed the button (consent text is shown). */
export async function sendFeedback({ predictionId, verdict, correctClass, blob }) {
  const body = new FormData();
  body.append("prediction_id", predictionId);
  body.append("verdict", verdict);
  if (correctClass) body.append("correct_class", correctClass);
  if (blob) body.append("file", blob, "leaf.jpg");
  let res;
  try {
    res = await fetch(`${API}/feedback`, { method: "POST", body });
  } catch {
    throw new ApiError("network");
  }
  if (!res.ok) throw new ApiError("generic");
  return res.json();
}
