/** The signature element: a camera-style frame with corner brackets.
 *  state: idle | over (file dragged on it) | scan (analysing) | stop (photo rejected) */
export default function Viewfinder({ state = "idle", children, ...rest }) {
  return (
    <div className={`vf vf-${state}`} {...rest}>
      {children}
      <i className="vf-c vf-tl" aria-hidden="true" />
      <i className="vf-c vf-tr" aria-hidden="true" />
      <i className="vf-c vf-bl" aria-hidden="true" />
      <i className="vf-c vf-br" aria-hidden="true" />
      {state === "scan" && <span className="vf-scan" aria-hidden="true" />}
    </div>
  );
}
