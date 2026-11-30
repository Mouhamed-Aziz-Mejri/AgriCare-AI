// Small inline icons (stroke = currentColor) so nothing is loaded from the network.
const base = { width: 24, height: 24, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", strokeWidth: 1.8, strokeLinecap: "round", strokeLinejoin: "round", "aria-hidden": true, focusable: "false" };
const make = (children) => (props) => <svg {...base} {...props}>{children}</svg>;

export const Camera = make(<><path d="M4 8h3l1.5-2h7L17 8h3v11H4z" /><circle cx="12" cy="13" r="3.5" /></>);
export const Gallery = make(<><rect x="4" y="5" width="16" height="14" rx="2" /><circle cx="9" cy="10" r="1.5" /><path d="M4 17l5-4 4 3 3-2 4 3" /></>);
export const Sun = make(<><circle cx="12" cy="12" r="4" /><path d="M12 3v2M12 19v2M3 12h2M19 12h2M5.6 5.6l1.4 1.4M17 17l1.4 1.4M18.4 5.6L17 7M7 17l-1.4 1.4" /></>);
export const Focus = make(<><path d="M4 9V5h4M20 9V5h-4M4 15v4h4M20 15v4h-4" /><circle cx="12" cy="12" r="1.5" /></>);
export const Check = make(<path d="M5 12.5l4.5 4.5L19 7" />);
export const Alert = make(<><path d="M12 4l9 16H3z" /><path d="M12 10v4M12 17.5v.01" /></>);
export const Info = make(<><circle cx="12" cy="12" r="9" /><path d="M12 11v5M12 8v.01" /></>);
export const Close = make(<path d="M6 6l12 12M18 6L6 18" />);
export const Upload = make(<path d="M12 16V5m0 0L8 9m4-4l4 4M5 19h14" />);
export const LeafMark = (props) => (
  <svg viewBox="0 0 32 32" width="28" height="28" aria-hidden="true" focusable="false" {...props}>
    <path fill="currentColor" d="M26 4C13 4 5 11 5 20c0 2 .5 4 1.6 5.6C8 20 12 15 18 12c-4 3-7.5 7.5-9 14 1.2.6 2.6 1 4 1 9 0 13-9 13-23Z" />
  </svg>
);

// Faint leaf outline used as the guide inside the viewfinder
export const LeafGuide = (props) => (
  <svg viewBox="0 0 200 200" aria-hidden="true" focusable="false" {...props}>
    <g fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
      <path d="M100 22C58 40 38 78 46 118c6 30 30 52 54 62 24-10 48-32 54-62 8-40-12-78-54-96Z" />
      <path d="M100 30v150" />
      <path d="M100 70L72 54M100 70l28-16M100 104L64 84M100 104l36-20M100 138L70 120M100 138l30-18" opacity=".7" />
    </g>
  </svg>
);
