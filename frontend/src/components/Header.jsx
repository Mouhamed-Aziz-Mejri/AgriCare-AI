import { LANGS } from "../i18n.js";
import { LeafMark } from "../icons.jsx";

export default function Header({ lang, onLang }) {
  return (
    <header className="header">
      <div className="brand"><LeafMark /><span>AgriCare AI</span></div>
      <div className="lang" role="group" aria-label="Language">
        {LANGS.map((l) => (
          <button key={l.code} type="button" lang={l.code} title={l.name}
            className={l.code === lang ? "lang-btn is-active" : "lang-btn"}
            aria-pressed={l.code === lang} onClick={() => onLang(l.code)}>
            {l.label}
          </button>
        ))}
      </div>
    </header>
  );
}
