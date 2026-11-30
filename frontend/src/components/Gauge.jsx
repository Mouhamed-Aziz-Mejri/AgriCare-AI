import { useEffect, useState } from "react";

/** Confidence ring. Draws once when the result appears (the single reveal on this screen). */
export default function Gauge({ value, tone }) {
  const R = 34, C = 2 * Math.PI * R;
  const [v, setV] = useState(0);
  useEffect(() => { const id = requestAnimationFrame(() => setV(value)); return () => cancelAnimationFrame(id); }, [value]);
  return (
    <svg className={`gauge tone-${tone}`} viewBox="0 0 80 80" role="img" aria-label={`${Math.round(value * 100)} %`}>
      <circle className="gauge-track" cx="40" cy="40" r={R} />
      <circle className="gauge-fill" cx="40" cy="40" r={R} strokeDasharray={C} strokeDashoffset={C * (1 - v)} transform="rotate(-90 40 40)" />
      <text x="40" y="45" textAnchor="middle" className="gauge-text">{Math.round(value * 100)}%</text>
    </svg>
  );
}
