import Viewfinder from "./Viewfinder.jsx";
import { Alert } from "../icons.jsx";

export default function Preview({ t, url, error, onAnalyse, onChange }) {
  return (
    <section className="single">
      <Viewfinder><img className="vf-photo" src={url} alt="" /></Viewfinder>
      {error && <p className="alert" role="alert"><Alert width={20} height={20} />{t.errors[error] ?? t.errors.generic}</p>}
      <div className="actions">
        <button className="btn btn-primary" type="button" onClick={onAnalyse}>{t.analyse}</button>
        <button className="btn btn-quiet" type="button" onClick={onChange}>{t.changePhoto}</button>
      </div>
    </section>
  );
}
