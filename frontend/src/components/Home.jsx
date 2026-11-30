import { useRef, useState } from "react";
import Viewfinder from "./Viewfinder.jsx";
import { Alert, Camera, Focus, Gallery, LeafGuide, Sun, Upload } from "../icons.jsx";
import { LeafMark } from "../icons.jsx";
import { conditionName, plantName } from "../i18n.js";

const TIP_ICONS = [LeafMark, Sun, Focus];

export default function Home({ t, lang, error, onFile, history, onClearHistory }) {
  const camera = useRef(null);
  const gallery = useRef(null);
  const [over, setOver] = useState(false);

  const pick = (e) => {
    const f = e.target.files?.[0];
    e.target.value = "";                         // allow choosing the same file again
    if (f) onFile(f);
  };
  const drop = (e) => {
    e.preventDefault(); setOver(false);
    const f = e.dataTransfer?.files?.[0];
    if (f) onFile(f);
  };
  const fmt = (ts) => new Intl.DateTimeFormat(lang, { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }).format(ts);

  return (
    <section className="home">
      <div className="home-copy">
        <h1 className="headline">
          {t.headline.map((line) => <span key={line}>{line}</span>)}
        </h1>
        <ul className="tips">
          {t.tips.map((tip, i) => {
            const Icon = TIP_ICONS[i];
            return (
              <li key={tip}>
                <span className="tip-icon"><Icon width={22} height={22} /></span>
                <span><strong>{t.tipTitles[i]}</strong><br />{tip}</span>
              </li>
            );
          })}
        </ul>
      </div>

      <div className="home-capture">
        {error && <p className="alert" role="alert"><Alert width={20} height={20} />{t.errors[error] ?? t.errors.generic}</p>}
        <Viewfinder state={over ? "over" : "idle"}
          onDragOver={(e) => { e.preventDefault(); setOver(true); }}
          onDragLeave={() => setOver(false)} onDrop={drop}>
          <div className="vf-empty">
            <LeafGuide className="vf-guide" />
            <p className="vf-hint">{t.frameHint}</p>
            <p className="vf-drop"><Upload width={16} height={16} />{t.dropHint}</p>
          </div>
        </Viewfinder>
        <div className="actions">
          <button className="btn btn-primary" type="button" onClick={() => camera.current.click()}>
            <Camera />{t.takePhoto}
          </button>
          <button className="btn btn-quiet" type="button" onClick={() => gallery.current.click()}>
            <Gallery />{t.choosePhoto}
          </button>
        </div>
        <input ref={camera} type="file" accept="image/*" capture="environment" hidden onChange={pick} />
        <input ref={gallery} type="file" accept="image/*" hidden onChange={pick} />
      </div>

      {history.length > 0 && (
        <div className="recent">
          <div className="recent-head">
            <h2>{t.recentTitle}</h2>
            <button type="button" className="link" onClick={onClearHistory}>{t.clear}</button>
          </div>
          <ul>
            {history.map((h) => (
              <li key={h.id}>
                {h.thumb ? <img src={h.thumb} alt="" width="48" height="48" /> : <span className="thumb-empty" />}
                <span className="recent-text">
                  <strong>{conditionName(lang, h)}</strong>
                  <span>{plantName(lang, h.plant)} · {fmt(h.ts)}</span>
                </span>
                <span className={`pill ${h.healthy ? "pill-good" : h.status === "low_confidence" ? "pill-warn" : "pill-bad"}`}>
                  {Math.round(h.confidence * 100)} %
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}
