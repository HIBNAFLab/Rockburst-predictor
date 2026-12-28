from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import streamlit as st

st.set_page_config(page_title="Rockburst Predictor", page_icon="⛰️", layout="centered")
ROOT = Path(__file__).resolve().parent
FIELDS = {
    "rh": ("Maximum tangential stress · σθ (MPa)", 2.60, 167.20),
    "rh/rc": ("Stress to compressive strength ratio · σθ/σc", 0.10, 1.00),
    "rc/rt": ("Compressive to tensile strength ratio · σc/σt", 4.48, 55.00),
    "WET": ("Strain energy storage index · WET", 0.85, 9.30),
}
LABELS = {1:"None", 2:"Moderate", 3:"Strong", 4:"Violent"}
def load_model():
    import joblib
    import numpy as np
    import pandas as pd
    def get(name):
        return joblib.load(ROOT / (name + ".joblib"))
    model = get("Best_CatBoost_Classifier")
    poly = get("PolyTransformer_Classification")
    scaler = get("Scaler_Classification")
    encoder = get("LabelEncoder_Classification")
    codes = encoder.inverse_transform(np.asarray(model.classes_, dtype=int))
    if sorted(codes) != sorted(LABELS) or list(poly.feature_names_in_) != list(FIELDS):
        raise ValueError("Check the feature order and encoded labels.")
    return np, pd, model, poly, scaler, [LABELS[c] for c in codes]

@st.cache_resource(show_spinner=False)
def preload():
    pool = ThreadPoolExecutor(max_workers=1)
    task = pool.submit(load_model)
    pool.shutdown(wait=False)
    return task

def predict(values):
    task = preload()
    if not task.done():
        with st.spinner("Loading the model for the first prediction…"):
            task.result()
    np, pd, model, poly, scaler, names = task.result()
    x = pd.DataFrame([values], columns=list(FIELDS))
    ready = scaler.transform(poly.transform(x))
    p = np.asarray(model.predict_proba(ready, thread_count=1)[0], dtype=float)
    if p.shape != (4,) or not np.all((0 <= p) & (p <= 1)) or not np.isclose(p.sum(), 1):
        raise ValueError("Invalid model probabilities.")
    return dict(zip(names, p))

def set_inputs(example):
    for key, value in zip(FIELDS, ["60", "0.45", "18", "4.2"] if example else [""]*4):
        st.session_state[key] = value

# st.caption("GEOMECHANICS   /   CATBOOST")
st.title("⛰️ Rockburst Predictor")
st.write("Enter rock properties to estimate the probability of the severity class.")
# st.write("Enter four rock properties to estimate the probability of each severity class.")
with st.container(border=True):
    cols = st.columns(2)
    values = {}
    errors = []
    for i,(key,(label,lo,hi)) in enumerate(FIELDS.items()):
        raw = cols[i%2].text_input(label, key=key, placeholder=f"{lo:.2f} – {hi:.2f}")
        try:
            value = float(raw)
        except ValueError:
            value = float("nan")
        if lo <= value <= hi:
            values[key] = value
        else:
            errors.append(f"{label} requires a value from {lo:.2f} to {hi:.2f}.")
    a,b,c = st.columns(3)
    run = a.button("Predict", type="primary", width="stretch")
    b.button("Load example", on_click=set_inputs, args=(True,), width="stretch")
    c.button("Clear", on_click=set_inputs, args=(False,), width="stretch")
preload()
if run:
    if errors:
        st.error("\n\n".join(errors))
    else:
        try:
            probs = predict(values)
        except Exception as exc:
            st.error(f"Prediction unavailable. Check the model files and versions. {exc}")
        else:
            best = max(probs, key=probs.get)
            with st.container(border=True):
                st.caption("PREDICTED ROCKBURST SEVERITY")
                st.subheader(f"{best} · {probs[best]:.2%}")
                st.caption("Class-wise prediction probabilities")
                for name in LABELS.values():
                    st.progress(float(probs[name]), text=f"{name}  ·  {probs[name]:.2%}")
                st.caption("Model probabilities are estimates. Use independent engineering assessment for safety decisions.")
st.caption("Developed by IA Tijani, AI Lawal, S Kwon, & H Haroglu")
# st.divider()
st.warning(
    "**Disclaimer:** This application is intended for research and "
    "educational purposes only. Predictions are subject to uncertainty "
    "and should not replace site-specific investigations, field monitoring, "
    "or professional engineering judgment. The authors assume no liability "
    "for its use.",
    icon="⚠️"
)
