import { useEffect, useState } from "react";
import Viewfinder from "./Viewfinder.jsx";

export default function Loading({ t, url }) {
  const [i, setI] = useState(0);
  useEffect(() => {                                   // rotate the real photo tips while the model works
    const id = setInterval(() => setI((x) => (x + 1) % t.tips.length), 3500);
    return () => clearInterval(id);
  }, [t]);
  return (
    <section className="single" aria-busy="true">
      <Viewfinder state="scan"><img className="vf-photo" src={url} alt="" /></Viewfinder>
      <p className="status" role="status">{t.analysing}</p>
      <div className="wait">
        <h2>{t.waitTitle}</h2>
        <p aria-live="polite">{t.tips[i]}</p>
      </div>
    </section>
  );
}
