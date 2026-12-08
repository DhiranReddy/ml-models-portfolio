"""One Streamlit demo for every model. Run: streamlit run app.py"""
import json

import pandas as pd
import streamlit as st
from PIL import Image

from common.tabular import ARTIFACTS

MODELS = {
    "Spam filter": "spam",
    "House price": "house_price",
    "Breast cancer": "breast_cancer",
    "Heart disease": "heart_disease",
    "Pneumonia (chest X-ray)": "pneumonia",
    "Skin lesion": "skin_lesion",
    "Diabetic retinopathy": "retinopathy",
}

st.set_page_config(page_title="ML models portfolio")
st.sidebar.title("ML models portfolio")
choice = st.sidebar.radio("Model", list(MODELS))
name = MODELS[choice]
meta_path = ARTIFACTS / name / "metrics.json"

st.title(choice)
if not meta_path.exists():
    st.warning(f"No trained model in artifacts/{name}. Run `python scripts/fetch_weights.py` or `make {name}`.")
    st.stop()
meta = json.loads(meta_path.read_text())
st.caption(meta["notes"])
if meta["task"] != "regression":
    st.info("Educational demo, not a medical or security tool.", icon="⚠️")


@st.cache_resource
def tabular_model(n):
    from common.tabular import load
    return load(n)


@st.cache_resource
def image_model(n):
    from common.vision import load
    return load(n)


if meta["task"] == "image":
    import torch

    file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
    if file:
        img = Image.open(file)
        st.image(img, width=256)
        net, tf, _ = image_model(name)
        with torch.no_grad():
            probs = torch.softmax(net(tf(img).unsqueeze(0)), 1)[0].numpy()
        st.bar_chart(pd.Series(probs, index=meta["labels"], name="probability"))
elif name == "spam":
    text = st.text_area("Message", meta["example_input"][0]["text"])
    p = tabular_model(name).predict_proba(pd.DataFrame({"text": [text]}))[0, 1]
    st.metric("Spam probability", f"{p:.1%}")
else:
    st.write("Edit the values (pre-filled with a held-out test example):")
    row = st.data_editor(pd.DataFrame(meta["example_input"]), hide_index=True)
    model = tabular_model(name)
    if meta["task"] == "regression":
        st.metric("Predicted median house value (1990 USD)", f"${model.predict(row)[0]:,.0f}")
    else:
        p = model.predict_proba(row)[0, 1]
        st.metric(f"Probability of {meta['labels'][1]}", f"{p:.1%}")
        flag = meta["labels"][int(p >= meta["threshold"])]
        st.write(f"Decision at the model's threshold ({meta['threshold']:.2f}, chosen in cross-validation): **{flag}**")

with st.expander("Test-set metrics"):
    st.json(meta["test"])
