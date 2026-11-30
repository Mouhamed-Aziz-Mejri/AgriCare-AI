import { useState } from "react";

/** Drag-to-reveal: left = Grad-CAM overlay, right = original photo. Native range input => touch, mouse and keyboard work. */
export default function CompareSlider({ original, overlay, chipLeft, chipRight, label }) {
  const [pos, setPos] = useState(55);
  return (
    <div className="compare" dir="ltr" style={{ "--pos": `${pos}%` }}>
      <img className="compare-img" src={original} alt="" draggable="false" />
      <img className="compare-img compare-over" src={overlay} alt="" draggable="false" />
      <span className="compare-chip compare-chip-start">{chipLeft}</span>
      <span className="compare-chip compare-chip-end">{chipRight}</span>
      <span className="compare-line" aria-hidden="true" />
      <span className="compare-handle" aria-hidden="true">‹ ›</span>
      <input className="compare-range" type="range" min="0" max="100" value={pos} aria-label={label}
        onChange={(e) => setPos(Number(e.target.value))} />
    </div>
  );
}
