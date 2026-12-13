import { conditionName, plantName } from "../i18n.js";
import { Alert, Check, Close, Info } from "../icons.jsx";
import CompareSlider from "./CompareSlider.jsx";
import Feedback from "./Feedback.jsx";
import Gauge from "./Gauge.jsx";
import Viewfinder from "./Viewfinder.jsx";

export default function Result({ t, lang, data, photoUrl, blob, onRetake, onNew }) {
  const { status, message, prediction: p, info, images, disclaimer } = data;

  // Rejected photo, or a result that cannot be trusted: no diagnosis is shown.
  if (status === "invalid_image" || status === "unknown") {
    const title = status === "invalid_image" ? t.invalidTitle : t.unknownTitle;
    return (
      <section className="single">
        <Viewfinder state="stop"><img className="vf-photo" src={photoUrl} alt="" /></Viewfinder>
        <div className="stop" role="alert">
          <Close width={22} height={22} />
          <div><h1>{title}</h1><p>{message}</p></div>
        </div>
        <p className="disclaimer"><Info width={18} height={18} />{disclaimer}</p>
        <div className="actionbar"><button className="btn btn-primary" type="button" onClick={onRetake}>{t.retake}</button></div>
      </section>
    );
  }

  const low = status === "low_confidence";
  const healthy = p.healthy && !low;
  const tone = low ? "warn" : healthy ? "good" : "bad";
  const chip = low ? t.chipUncertain : p.healthy ? t.chipHealthy : t.chipDisease;
  const others = (p.top_k || []).slice(1);

  return (
    <section className="result">
      <div className="result-media">
        {images && (
          <figure>
            <Viewfinder>
              <CompareSlider original={images.original_image} overlay={images.overlay_image}
                chipLeft={t.chipAi} chipRight={t.chipPhoto} label={t.sliderLabel} />
            </Viewfinder>
            <div className="legend" dir="ltr" aria-hidden="true"><span>{t.legendLow}</span><i /><span>{t.legendHigh}</span></div>
            <figcaption><strong>{t.compareTitle}.</strong> {t.compareHelp}</figcaption>
          </figure>
        )}
      </div>

      <div className="result-body">
        <header className={`verdict verdict-${tone}`}>
          <div className="verdict-text">
            <span className={`chip chip-${tone}`}>
              {tone === "good" ? <Check width={16} height={16} strokeWidth={3} /> : <Alert width={16} height={16} />}{chip}
            </span>
            <p className="plant">{plantName(lang, p.plant)}</p>
            <h1>{conditionName(lang, p)}</h1>
          </div>
          <div className="verdict-gauge">
            <Gauge value={p.confidence} tone={tone} />
            <span>{t.confidence}</span>
          </div>
        </header>
        <p className="conf-note">{t.confNote}</p>

        {low && message && (
          <div className="notice" role="note"><Alert width={20} height={20} /><div><h2>{t.lowTitle}</h2><p>{message}</p></div></div>
        )}

        {info && (
          <>
            <div className="block"><h2>{t.meaning}</h2><p>{info.summary}</p></div>
            {info.symptoms?.length > 0 && (
              <div className="block"><h2>{t.symptoms}</h2>
                <ul className="dots">{info.symptoms.map((s) => <li key={s}>{s}</li>)}</ul></div>
            )}
            {info.actions?.length > 0 && (
              <div className="block"><h2>{t.actions}</h2>
                <ul className="checks">{info.actions.map((s) => <li key={s}><Check width={18} height={18} strokeWidth={2.6} /><span>{s}</span></li>)}</ul></div>
            )}
          </>
        )}

        {others.length > 0 && (
          <div className="block"><h2>{t.others}</h2>
            <ul className="others">
              {others.map((o) => (
                <li key={o.class_name}>
                  <span>{plantName(lang, o.plant)} – {conditionName(lang, o)}</span>
                  <span className="num">{Math.round(o.confidence * 100)} %</span>
                </li>
              ))}
            </ul>
          </div>
        )}

        {data.prediction_id && <Feedback key={data.prediction_id} t={t} lang={lang} predictionId={data.prediction_id} blob={blob} />}

        <p className="disclaimer"><Info width={18} height={18} />{disclaimer}</p>
        <div className="actionbar"><button className="btn btn-primary" type="button" onClick={onNew}>{t.scanAnother}</button></div>
      </div>
    </section>
  );
}
