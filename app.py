import json
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

# ----------------------------
# Page config
# ----------------------------
st.set_page_config(
    page_title="Smart Recycling Assistant",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------
# Fancy CSS (background + cards + nicer widgets)
# ----------------------------
st.markdown(
    """
<style>
/* Main background */
.stApp {
  background: radial-gradient(1200px 600px at 10% 10%, rgba(105,183,255,0.25), transparent 60%),
              radial-gradient(900px 500px at 90% 20%, rgba(160,255,200,0.18), transparent 55%),
              radial-gradient(900px 500px at 20% 90%, rgba(255,190,120,0.12), transparent 55%),
              linear-gradient(135deg, #070A12 0%, #0B1220 40%, #091629 100%);
}

/* Remove default top padding a bit */
.block-container {
  padding-top: 1.2rem;
}

/* Glass card */
.card {
  background: rgba(255,255,255,0.07);
  border: 1px solid rgba(255,255,255,0.12);
  border-radius: 18px;
  padding: 18px 18px 14px 18px;
  box-shadow: 0 18px 45px rgba(0,0,0,0.35);
  backdrop-filter: blur(10px);
}

/* Title styling */
.h1 {
  font-size: 2.2rem;
  font-weight: 800;
  letter-spacing: -0.02em;
  margin: 0 0 0.25rem 0;
}
.sub {
  color: rgba(255,255,255,0.72);
  margin-top: 0;
}

/* Badge */
.badge {
  display: inline-block;
  padding: 6px 10px;
  border-radius: 999px;
  font-size: 0.85rem;
  font-weight: 700;
  border: 1px solid rgba(255,255,255,0.14);
  background: rgba(255,255,255,0.06);
}

/* Big prediction text */
.pred {
  font-size: 2.0rem;
  font-weight: 900;
  margin: 0.1rem 0 0.35rem 0;
}
.muted {
  color: rgba(255,255,255,0.72);
}

/* Make dataframe look cleaner */
[data-testid="stDataFrame"] {
  border-radius: 14px;
  overflow: hidden;
  border: 1px solid rgba(255,255,255,0.12);
}

/* Sidebar background */
section[data-testid="stSidebar"] > div {
  background: linear-gradient(180deg, rgba(255,255,255,0.06), rgba(255,255,255,0.03));
  border-right: 1px solid rgba(255,255,255,0.08);
}

/* File uploader box */
div[data-testid="stFileUploader"] > section {
  background: rgba(255,255,255,0.06);
  border: 1px dashed rgba(255,255,255,0.22);
  border-radius: 16px;
  padding: 10px;
}

/* Metric container */
div[data-testid="stMetric"] {
  background: rgba(255,255,255,0.06);
  border: 1px solid rgba(255,255,255,0.12);
  border-radius: 16px;
  padding: 10px 12px;
}
</style>
""",
    unsafe_allow_html=True,
)

# ----------------------------
# Load model + class names
# ----------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("best_model.keras")

@st.cache_data
def load_class_names():
    with open("class_names.json", "r") as f:
        return json.load(f)

model = load_model()
class_names = load_class_names()

# Infer expected input size from model
input_shape = model.input_shape  # (None, H, W, 3)
H, W = int(input_shape[1]), int(input_shape[2])
IMG_SIZE = (W, H)

# ----------------------------
# Sidebar
# ----------------------------
with st.sidebar:
    st.markdown("## ♻️ Smart Recycling Assistant")
    st.write(
        "Upload a waste item photo and the AI model will predict the material category."
    )
    st.markdown("---")
    st.markdown("### Tips for best results")
    st.write("• Bright lighting\n\n• Simple background\n\n• Full object in frame")
    st.markdown("---")
    st.markdown("### Screenshot-friendly mode")
    show_topk = st.slider("Top-K to display", 3, 6, 3)
    table_height = st.slider("Probability table height", 320, 900, 560, step=20)
    show_chart = st.toggle("Show bar chart", value=True)
    st.markdown("---")
    st.caption("DLOR Part 2 Deployment Demo")

# ----------------------------
# Helpers
# ----------------------------
def prepare_image(pil_img: Image.Image) -> np.ndarray:
    pil_img = pil_img.convert("RGB")
    pil_img = pil_img.resize(IMG_SIZE)
    arr = np.array(pil_img).astype(np.float32)  # keep 0..255
    arr = np.expand_dims(arr, axis=0)           # (1, H, W, 3)
    return arr

def confidence_label(conf: float):
    # For nice UI labels
    if conf >= 0.85:
        return "High", "✅"
    if conf >= 0.60:
        return "Medium", "⚠️"
    return "Low", "❗"

# ----------------------------
# Header (card)
# ----------------------------
st.markdown(
    """
<div class="card">
  <div class="h1">♻️ Waste Image Classifier</div>
  <p class="sub">DLOR Part 2 — Upload an image to classify the waste category. Designed for demo + screenshots.</p>
  <span class="badge">TensorFlow + Streamlit</span>
</div>
""",
    unsafe_allow_html=True,
)

st.write("")  # spacer

# ----------------------------
# Main layout
# ----------------------------
left, right = st.columns([1.05, 1.0], gap="large")

with left:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Upload")
    uploaded = st.file_uploader(
        "Choose an image file",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed",
    )
    st.markdown(
        f'<p class="muted">Expected input size: <b>{H}×{W}</b></p>',
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    if uploaded:
        img = Image.open(uploaded)
        st.write("")
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Preview")
        st.image(img, caption="Uploaded image", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Prediction")
    if not uploaded:
        st.info("Upload an image to see the prediction, confidence, and probability breakdown.")
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        img = Image.open(uploaded)
        x = prepare_image(img)
        probs = model.predict(x, verbose=0)[0]

        pred_idx = int(np.argmax(probs))
        pred_class = class_names[pred_idx]
        conf = float(probs[pred_idx])

        level, icon = confidence_label(conf)

        # Big display
        st.markdown(f'<div class="pred">{icon} {pred_class.upper()}</div>', unsafe_allow_html=True)
        c1, c2 = st.columns([1, 1])
        with c1:
            st.metric("Confidence", f"{conf*100:.2f}%")
        with c2:
            st.metric("Confidence Level", level)

        # Top-K list
        st.write("")
        st.markdown("### Top-K probabilities")
        topk_idx = np.argsort(probs)[::-1][:show_topk]
        for rank, i in enumerate(topk_idx, start=1):
            st.write(f"**{rank}. {class_names[int(i)]}** — `{float(probs[int(i)]):.4f}`")

        st.markdown("</div>", unsafe_allow_html=True)

        st.write("")
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Probability Breakdown (for screenshots)")

        # Table (bigger + formatted)
        prob_df = pd.DataFrame({
            "Class": class_names,
            "Probability": [float(p) for p in probs],
            "Percent": [float(p)*100 for p in probs],
        }).sort_values("Probability", ascending=False).reset_index(drop=True)

        # Make the table BIG + readable
        st.dataframe(
            prob_df.style.format({"Probability": "{:.4f}", "Percent": "{:.2f}%"}),
            use_container_width=True,
            height=table_height,
        )

        # Optional chart
        if show_chart:
            st.write("")
            st.caption("Chart view (optional)")
            st.bar_chart(prob_df.set_index("Class")[["Probability"]])

        st.markdown("</div>", unsafe_allow_html=True)