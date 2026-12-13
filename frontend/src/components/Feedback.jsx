import { useState } from "react";
import { conditionName, plantName } from "../i18n.js";
import { fetchClasses, sendFeedback } from "../api.js";
import { Check } from "../icons.jsx";

const UNKNOWN = "__unknown__";

/** "Was this result correct?" -> feeds the expert review queue and the next retraining. */
export default function Feedback({ t, lang, predictionId, blob }) {
  const [step, setStep] = useState("ask");          // ask | choose | sending | done | error
  const [classes, setClasses] = useState([]);
  const [choice, setChoice] = useState(UNKNOWN);

  const submit = async (verdict, correctClass) => {
    setStep("sending");
    try {
      await sendFeedback({ predictionId, verdict, correctClass, blob });
      setStep("done");
    } catch {
      setStep("error");
    }
  };
  const onNo = async () => {
    setStep("choose");
    try { setClasses(await fetchClasses()); } catch { /* the list stays empty: only "other" is offered */ }
  };

  if (step === "done") {
    return <p className="feedback feedback-done" role="status"><Check width={18} height={18} strokeWidth={2.6} />{t.fbThanks}</p>;
  }
  return (
    <div className="feedback">
      <h2>{t.fbTitle}</h2>
      {step === "ask" && (
        <div className="fb-row">
          <button type="button" className="btn btn-quiet fb-btn" onClick={() => submit("correct")}>{t.fbYes}</button>
          <button type="button" className="btn btn-quiet fb-btn" onClick={onNo}>{t.fbNo}</button>
        </div>
      )}
      {(step === "choose" || step === "error") && (
        <div className="fb-choose">
          <label htmlFor="fb-class">{t.fbWhich}</label>
          <select id="fb-class" value={choice} onChange={(e) => setChoice(e.target.value)}>
            <option value={UNKNOWN}>{t.fbOther}</option>
            {classes.map((c) => (
              <option key={c.class_name} value={c.class_name}>{plantName(lang, c.plant)} – {conditionName(lang, c)}</option>
            ))}
          </select>
          <button type="button" className="btn btn-primary" onClick={() => submit("incorrect", choice)}>{t.fbSend}</button>
          {step === "error" && <p className="alert" role="alert">{t.errors.generic}</p>}
        </div>
      )}
      {step === "sending" && <p className="status" role="status">{t.fbSending}</p>}
      {step !== "done" && <p className="fb-consent">{t.fbConsent}</p>}
    </div>
  );
}
