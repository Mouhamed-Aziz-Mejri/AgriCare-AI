import { useCallback, useEffect, useState } from "react";
import { predict } from "./api.js";
import { makeThumbnail, resizeToBlob } from "./imageUtils.js";
import { clearHistory, loadHistory, saveScan } from "./history.js";
import { STRINGS } from "./i18n.js";
import Header from "./components/Header.jsx";
import Stepper from "./components/Stepper.jsx";
import Home from "./components/Home.jsx";
import Preview from "./components/Preview.jsx";
import Loading from "./components/Loading.jsx";
import Result from "./components/Result.jsx";

function initialLang() {
  try { return localStorage.getItem("agricare-lang") || "fr"; } catch { return "fr"; }
}
const STEP = { home: 0, preview: 0, loading: 1, result: 2 };

export default function App() {
  const [lang, setLang] = useState(initialLang);
  const [stage, setStage] = useState("home");      // home | preview | loading | result
  const [blob, setBlob] = useState(null);
  const [photoUrl, setPhotoUrl] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [history, setHistory] = useState(loadHistory);
  const t = STRINGS[lang];

  useEffect(() => {
    document.documentElement.lang = lang;
    document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";
    try { localStorage.setItem("agricare-lang", lang); } catch { /* private mode */ }
  }, [lang]);

  const reset = useCallback(() => {
    if (photoUrl) URL.revokeObjectURL(photoUrl);
    setBlob(null); setPhotoUrl(null); setResult(null); setError(null); setStage("home");
    window.scrollTo({ top: 0 });
  }, [photoUrl]);

  const onFile = useCallback(async (file) => {
    setError(null);
    try {
      const b = await resizeToBlob(file);
      setPhotoUrl((old) => { if (old) URL.revokeObjectURL(old); return URL.createObjectURL(b); });
      setBlob(b); setResult(null); setStage("preview");
    } catch (e) {
      setError(e.code || "badFile"); setStage("home");
    }
  }, []);

  // Paste an image from the clipboard on the home screen (desktop convenience).
  useEffect(() => {
    if (stage !== "home") return undefined;
    const onPaste = (e) => {
      const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
      if (item) onFile(item.getAsFile());
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [stage, onFile]);

  const analyse = useCallback(async (b, l, { remember, repeatOf } = { remember: true }) => {
    setStage("loading"); setError(null);
    try {
      const r = await predict(b, l, repeatOf);
      setResult(r); setStage("result");
      window.scrollTo({ top: 0 });
      if (remember && (r.status === "ok" || r.status === "low_confidence")) {
        const thumb = await makeThumbnail(b);
        setHistory(saveScan({
          id: Date.now(), ts: Date.now(), thumb, status: r.status, confidence: r.prediction.confidence,
          plant: r.prediction.plant, condition: r.prediction.condition, healthy: r.prediction.healthy,
        }));
      }
    } catch (e) {
      setError(e.code || "generic"); setStage("preview");
    }
  }, []);

  // Changing language on a result re-requests it so the advice text is translated too (not saved again).
  useEffect(() => {
    if (stage === "result" && result && result.lang !== lang) analyse(blob, lang, { remember: false, repeatOf: result.prediction_id });
  }, [lang]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="app">
      <Header lang={lang} onLang={setLang} />
      <Stepper t={t} current={STEP[stage]} />
      <main className="main">
        {stage === "home" && (
          <Home t={t} lang={lang} error={error} onFile={onFile} history={history}
            onClearHistory={() => setHistory(clearHistory())} />
        )}
        {stage === "preview" && (
          <Preview t={t} url={photoUrl} error={error} onAnalyse={() => analyse(blob, lang)} onChange={reset} />
        )}
        {stage === "loading" && <Loading t={t} url={photoUrl} />}
        {stage === "result" && result && (
          <Result t={t} lang={lang} data={result} photoUrl={photoUrl} blob={blob} onRetake={reset} onNew={reset} />
        )}
      </main>
    </div>
  );
}
