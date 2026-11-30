import { Check } from "../icons.jsx";

/** Photo -> Analysis -> Result. A real sequence, so it is shown as one (ticks, not numbers). */
export default function Stepper({ t, current }) {
  const steps = [t.stepPhoto, t.stepAnalysis, t.stepResult];
  return (
    <ol className="steps" aria-label={steps.join(" > ")}>
      {steps.map((label, i) => {
        const state = i < current ? "done" : i === current ? "now" : "next";
        return (
          <li key={label} className={`step step-${state}`} aria-current={state === "now" ? "step" : undefined}>
            <span className="step-dot">{state === "done" && <Check width={14} height={14} strokeWidth={3} />}</span>
            <span className="step-label">{label}</span>
          </li>
        );
      })}
    </ol>
  );
}
