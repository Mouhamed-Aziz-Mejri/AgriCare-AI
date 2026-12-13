"""Expert review queue (human-in-the-loop). An agronomist labels the photos the model was unsure about.
Those labels override farmer feedback and become training data for the next retraining.

    streamlit run review_app.py          ->  http://localhost:8501
"""
import shutil
from pathlib import Path

import streamlit as st

from agricare.config import load_params
from agricare.inference.labels import parse_class
from agricare.mlops import store
from agricare.mlops.dashboard import summary
from agricare.mlops.retrain import class_names_for

st.set_page_config(page_title="AgriCare – expert review", page_icon="🌿", layout="wide")
params = load_params()
classes = class_names_for(params)
need = params["retrain"]["min_feedback"]

s = summary()
labelled = s["labeled_feedback_images"]
st.title("🌿 AgriCare AI – expert review queue")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Waiting for review", s["pending_expert_review"])
c2.metric("Labelled photos", f"{labelled} / {need}")
c3.metric("Uncertain rate", f"{s['uncertain_rate']*100:.1f}%")
c4.metric("Farmer-confirmed accuracy", "-" if s["farmer_feedback_accuracy"] is None else f"{s['farmer_feedback_accuracy']*100:.1f}%")
st.progress(min(1.0, labelled / need), text="Retraining readiness" + (" - enough labelled photos!" if labelled >= need else ""))
st.divider()

if not classes:
    st.error("No class list found (data/splits/classes.json or the model checkpoint).")
    st.stop()

skipped = st.session_state.setdefault("skipped", set())
queue = [p for p in store.pending_review() if p["id"] not in skipped]
if not queue:
    st.success("The review queue is empty. 🎉")
    st.stop()

item = queue[0]
left, right = st.columns([1, 1])
with left:
    st.image(item["image"])
with right:
    st.subheader("What the model thought")
    st.caption(f"photo {item['id']} · status: {item['status']} · {len(queue)} waiting")
    for name, conf in item.get("top_k", []):
        info = parse_class(name)
        st.write(f"**{conf*100:.0f}%** – {info['plant']} / {info['condition']}")
    st.subheader("Your decision")
    options = [store.UNKNOWN] + classes
    label = lambda c: "Not a supported leaf / cannot tell" if c == store.UNKNOWN else f"{parse_class(c)['plant']} – {parse_class(c)['condition']}"
    choice = st.selectbox("Correct class", options, format_func=label, key=f"sel_{item['id']}")
    b1, b2 = st.columns(2)
    if b1.button("Save label", type="primary"):
        dst = store.FB_IMAGES / f"{item['id']}.jpg"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(item["image"], dst)
        store.add_feedback({"id": item["id"], "source": "expert", "verdict": "incorrect", "predicted_class": item.get("class"),
                            "confidence": item.get("confidence"), "correct_class": choice,
                            "image": dst.as_posix() if choice != store.UNKNOWN else None})
        st.rerun()
    if b2.button("Skip"):
        skipped.add(item["id"])
        st.rerun()
