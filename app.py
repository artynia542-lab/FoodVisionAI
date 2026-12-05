import os
import json
import io

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
from PIL import Image
from ultralytics import YOLO
from torchvision import models, transforms


st.set_page_config(
    page_title="FoodVision AI",
    page_icon="🍔",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

with open(os.path.join(MODEL_DIR, "config.json"), "r", encoding="utf-8") as file:
    config = json.load(file)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------- PREMIUM UI ---------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

:root {
    --bg: #080e1b;
    --panel: #111c2e;
    --panel-2: #17243a;
    --line: rgba(164,184,214,.15);
    --muted: #9eacc2;
    --white: #f7f9fc;
    --orange: #ff9d32;
    --orange-2: #ffc16a;
}
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
.stApp {
    background:
      radial-gradient(ellipse at 82% 0%, rgba(255,145,48,.12), transparent 32%),
      radial-gradient(ellipse at 0% 35%, rgba(51,92,151,.16), transparent 35%),
      linear-gradient(145deg, #080e1b 0%, #0b1424 55%, #0a1020 100%);
    color: var(--white);
}
[data-testid="stHeader"] {background: rgba(8,14,27,.72);}
[data-testid="stToolbar"] {right: 1rem;}
.block-container {padding-top: 2rem; padding-bottom: 2.5rem; max-width: 1450px;}
h1,h2,h3,h4 {font-family:'Manrope',sans-serif!important;color:var(--white)!important;letter-spacing:-.4px;}
p, label, .stMarkdown, [data-testid="stCaptionContainer"] {color:#c4cede;}
small {color:var(--muted);}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#101b2d 0%,#0a1221 100%);
    border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] > div {padding-top:1.2rem;}
[data-testid="stSidebar"] * {color:#e8edf6;}
.sidebar-brand {text-align:center;padding:16px 8px 22px;}
.sidebar-logo {
    width:66px;height:66px;border-radius:22px;margin:0 auto 12px;
    display:flex;align-items:center;justify-content:center;font-size:34px;
    background:linear-gradient(145deg,#ffbd68,#ff8727);
    box-shadow:0 10px 35px rgba(255,145,48,.22);
}
.sidebar-name {font-family:'Manrope',sans-serif;font-size:23px;font-weight:800;letter-spacing:-1px;}
.sidebar-name span {color:var(--orange);}
.sidebar-tag {font-size:11px;color:#91a2bb;letter-spacing:1.5px;text-transform:uppercase;margin-top:4px;}
[data-testid="stRadio"] label {font-weight:600;}
[data-testid="stRadio"] > div {gap:7px;}
[data-testid="stRadio"] label[data-checked="true"] {
    background:rgba(255,157,50,.13);border:1px solid rgba(255,157,50,.3);
    border-radius:11px;padding:9px 11px;
}
.hero {
    position:relative;overflow:hidden;
    background:linear-gradient(115deg,rgba(24,39,62,.98),rgba(20,31,50,.94) 58%,rgba(76,46,29,.72));
    border:1px solid rgba(180,196,220,.19);border-radius:24px;
    padding:34px 36px;margin:0 0 26px;
    box-shadow:0 18px 55px rgba(0,0,0,.18);
}
.hero:after {
    content:'🍔';position:absolute;right:6%;top:50%;transform:translateY(-50%);
    font-size:105px;opacity:.13;filter:drop-shadow(0 10px 25px #000);
}
.eyebrow {color:#ffb45c;font-size:11px;font-weight:800;letter-spacing:2px;text-transform:uppercase;margin-bottom:10px;}
.hero-title {font-family:'Manrope',sans-serif;font-size:clamp(32px,4vw,48px);line-height:1.1;font-weight:800;letter-spacing:-2px;color:#fff;}
.hero-title span {color:var(--orange);}
.hero-sub {font-size:15px;color:#b7c4d8;margin-top:12px;max-width:650px;line-height:1.7;}
.status-pill {display:inline-block;margin-top:18px;padding:7px 12px;border-radius:30px;background:rgba(39,166,112,.13);border:1px solid rgba(77,220,157,.25);color:#79e4b0;font-size:11px;font-weight:700;letter-spacing:.7px;}
.section-kicker {font-size:11px;color:#ffb45c;font-weight:800;letter-spacing:1.7px;text-transform:uppercase;margin:24px 0 8px;}
.section-heading {font-family:'Manrope',sans-serif;font-size:24px;font-weight:800;color:#f8faff;margin-bottom:14px;}
.metric-card {
    background:linear-gradient(145deg,rgba(25,40,63,.96),rgba(16,27,45,.96));
    border:1px solid var(--line);border-radius:18px;padding:20px 21px;
    min-height:126px;box-shadow:0 12px 30px rgba(0,0,0,.10);
}
.metric-top {display:flex;align-items:center;justify-content:space-between;color:#a9b7cc;font-size:12px;font-weight:700;letter-spacing:.5px;}
.metric-icon {width:34px;height:34px;border-radius:11px;background:rgba(255,157,50,.13);display:flex;align-items:center;justify-content:center;font-size:17px;}
.metric-value {font-family:'Manrope',sans-serif;color:#fff;font-size:30px;font-weight:800;margin-top:13px;letter-spacing:-1px;}
.metric-note {font-size:11px;color:#8fa0b8;margin-top:3px;}
.feature-card {
    height:100%;background:linear-gradient(145deg,rgba(24,39,61,.94),rgba(15,26,43,.96));
    border:1px solid var(--line);border-radius:18px;padding:22px;
}
.feature-icon {font-size:25px;margin-bottom:12px;}
.feature-title {font-family:'Manrope',sans-serif;font-size:17px;font-weight:800;color:#fff;margin-bottom:7px;}
.feature-copy {font-size:13px;color:#aebbd0;line-height:1.65;}
.category-card {
    background:rgba(24,39,61,.85);border:1px solid var(--line);border-radius:14px;
    padding:15px 8px;text-align:center;font-weight:700;color:#eaf0f8;margin-bottom:10px;
}
.panel {
    background:linear-gradient(145deg,rgba(23,37,59,.95),rgba(14,25,42,.96));
    border:1px solid var(--line);border-radius:19px;padding:22px;
}
.muted {color:#9eacc2;font-size:13px;line-height:1.65;}
.result-card {
    background:linear-gradient(145deg,rgba(25,41,64,.98),rgba(15,27,45,.98));
    border:1px solid var(--line);border-radius:16px;padding:17px;margin:0 0 12px;
}
.result-title {font-family:'Manrope',sans-serif;color:#fff;font-size:15px;font-weight:800;margin-bottom:10px;}
.result-line {color:#c6d1e0;font-size:13px;line-height:1.8;}
.agree {color:#7be4b0;font-size:12px;font-weight:800;margin-top:8px;}
.disagree {color:#ffc16a;font-size:12px;font-weight:800;margin-top:8px;}
div.stButton > button, div.stDownloadButton > button {
    border-radius:12px;min-height:44px;font-weight:800;transition:all .18s ease;
}
div.stButton > button {
    background:linear-gradient(100deg,#ff922e,#ffb84f);color:#111827;border:0;
    box-shadow:0 7px 20px rgba(255,145,46,.16);
}
div.stButton > button:hover {background:linear-gradient(100deg,#ffb84f,#ff922e);color:#111827;transform:translateY(-1px);border:0;}
div.stDownloadButton > button {background:#1a2a43;color:#edf3fb;border:1px solid #40536f;}
div.stDownloadButton > button:hover {border-color:#ffad4d;color:#fff;}
[data-testid="stFileUploader"] {
    background:rgba(20,34,54,.72);border:1px dashed #526783;border-radius:16px;padding:13px;
}
[data-testid="stFileUploader"] section {background:transparent;}
[data-testid="stFileUploader"] button {border-radius:9px;}
[data-testid="stSlider"] [data-baseweb="slider"] {padding-top:8px;}
.stAlert {border-radius:13px;}
[data-testid="stMetric"] {
    background:rgba(22,36,57,.78);border:1px solid var(--line);
    padding:17px;border-radius:15px;
}
[data-testid="stDataFrame"] {border:1px solid var(--line);border-radius:13px;overflow:hidden;}
hr {border-color:var(--line);margin:25px 0;}
footer {visibility:hidden;}
@media(max-width:800px) {
    .block-container {padding:1rem 1rem 2rem;}
    .hero {padding:25px 21px;border-radius:18px;}
    .hero:after {font-size:65px;right:3%;opacity:.09;}
    .hero-title {font-size:34px;}
    .metric-card {min-height:110px;padding:16px;}
    .metric-value {font-size:25px;}
}
</style>
""", unsafe_allow_html=True)


# ----------------------------- MODEL LOADING ------------------------------
@st.cache_resource
def load_models():
    yolo_model = YOLO(os.path.join(MODEL_DIR, "best_yolo.pt"))
    cnn_model = models.mobilenet_v3_small(weights=None)
    cnn_model.classifier[3] = nn.Linear(cnn_model.classifier[3].in_features, 8)
    state = torch.load(
        os.path.join(MODEL_DIR, "best_cnn.pth"),
        map_location=DEVICE,
        weights_only=True,
    )
    cnn_model.load_state_dict(state)
    cnn_model.to(DEVICE)
    cnn_model.eval()
    return yolo_model, cnn_model


@st.cache_resource
def get_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def analyze_image(image, yolo_model, cnn_model, threshold):
    image_rgb = image.convert("RGB")
    result = yolo_model.predict(
        source=image_rgb, imgsz=640, conf=threshold, verbose=False
    )[0]

    rows = []
    transform = get_transform()

    for index, box in enumerate(result.boxes):
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(image_rgb.width, x2)
        y2 = min(image_rgb.height, y2)
        crop = image_rgb.crop((x1, y1, x2, y2))

        if crop.width == 0 or crop.height == 0:
            continue

        tensor = transform(crop).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            probabilities = F.softmax(cnn_model(tensor), dim=1)[0]

        cnn_confidence, cnn_index = probabilities.max(dim=0)
        yolo_index = int(box.cls.item())
        yolo_label = config["yolo_classes"][yolo_index]
        cnn_label = config["cnn_classes"][cnn_index.item()]

        rows.append({
            "Object": len(rows) + 1,
            "YOLO Prediction": yolo_label,
            "YOLO Confidence (%)": round(float(box.conf.item()) * 100, 2),
            "CNN Prediction": cnn_label,
            "CNN Confidence (%)": round(float(cnn_confidence.item()) * 100, 2),
            "Agreement": "Agree" if yolo_label == cnn_label else "Disagree",
        })

    annotated = result.plot()
    return rows, Image.fromarray(annotated[:, :, ::-1])


# ----------------------------- SIDEBAR ------------------------------------
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
      <div class="sidebar-logo">🍔</div>
      <div class="sidebar-name">Food<span>Vision</span> AI</div>
      <div class="sidebar-tag">Smart Food Recognition</div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "NAVIGATION",
        ["Dashboard", "Analyze Food", "Model Performance", "About"],
        label_visibility="collapsed",
        key="main_navigation",
        format_func=lambda item: {
            "Dashboard": "🏠  Dashboard",
            "Analyze Food": "🔍  Analyze Food",
            "Model Performance": "📊  Model Performance",
            "About": "ℹ️  About",
        }[item],
    )

    st.markdown("---")
    st.markdown("**AI ENGINE STATUS**")
    st.markdown(
        '<div class="muted">🟢 YOLO11n detector<br>🟢 MobileNetV3 classifier</div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown(
        '<div class="muted">FoodVision AI<br>Hybrid recognition system</div>',
        unsafe_allow_html=True,
    )


# ----------------------------- SHARED HEADER ------------------------------
st.markdown("""
<div class="hero">
  <div class="eyebrow">HYBRID ARTIFICIAL INTELLIGENCE</div>
  <div class="hero-title">FoodVision <span>AI</span></div>
  <div style="font-size:17px;font-weight:800;color:#ffb45c;margin-top:8px;">Detect. Recognize. Explore.</div>
  <div class="hero-sub">A smart food recognition experience combining object detection and deep-learning classification.</div>
  <span class="status-pill">● &nbsp; MODELS CONFIGURED</span>
</div>
""", unsafe_allow_html=True)


# ----------------------------- DASHBOARD ----------------------------------
if page == "Dashboard":
    st.markdown('<div class="section-kicker">OVERVIEW</div><div class="section-heading">Your AI Dashboard</div>', unsafe_allow_html=True)

    metrics = [
        ("FOOD CLASSES", "08", "🍽️", "Supported categories"),
        ("YOLO TEST mAP50", "67.12%", "🎯", "Object detection score"),
        ("CNN TEST ACCURACY", "78.95%", "🧠", "Ground-truth crop test"),
    ]
    metric_cols = st.columns(3)
    for col, (label, value, icon, note) in zip(metric_cols, metrics):
        with col:
            st.markdown(
                f'<div class="metric-card"><div class="metric-top"><span>{label}</span><span class="metric-icon">{icon}</span></div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown('<div class="section-kicker">GET STARTED</div><div class="section-heading">Explore FoodVision AI</div>', unsafe_allow_html=True)
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("""
        <div class="feature-card">
          <div class="feature-icon">🔍</div>
          <div class="feature-title">Analyze a food image</div>
          <div class="feature-copy">Upload a photo to detect food objects, classify each detected crop, and compare the two model predictions.</div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Start Food Analysis  →", use_container_width=True, key="start_analysis"):
            st.session_state["main_navigation"] = "Analyze Food"
            st.rerun()
    with right:
        st.markdown("""
        <div class="feature-card">
          <div class="feature-icon">⚡</div>
          <div class="feature-title">Powered by hybrid AI</div>
          <div class="feature-copy"><b>YOLO11n</b> locates food objects. <b>MobileNetV3-Small</b> classifies each crop. FoodVision shows agreement or disagreement without forcing a combined label.</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-kicker">SUPPORTED CATEGORIES</div><div class="section-heading">8 Food Classes</div>', unsafe_allow_html=True)
    categories = [
        ("🍔", "Hamburger"), ("🍕", "Pizza"), ("🥪", "Sandwiches"), ("🥟", "Croquette"),
        ("🌭", "Sausage"), ("🍗", "Fried Chicken"), ("🌭", "Hot Dog"), ("🍟", "French Fries"),
    ]
    category_cols = st.columns(4)
    for index, (emoji, name) in enumerate(categories):
        with category_cols[index % 4]:
            st.markdown(
                f'<div class="category-card"><div style="font-size:25px;margin-bottom:6px">{emoji}</div>{name}</div>',
                unsafe_allow_html=True,
            )


# ----------------------------- ANALYZE ------------------------------------
elif page == "Analyze Food":
    st.markdown('<div class="section-kicker">IMAGE RECOGNITION</div><div class="section-heading">Analyze Your Food</div>', unsafe_allow_html=True)
    st.markdown('<p class="muted">Upload a JPG, JPEG or PNG image. YOLO detects objects and the CNN classifies each detected crop.</p>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Choose a food image",
        type=["jpg", "jpeg", "png"],
        help="For best results, use a clear image with visible food items.",
    )
    threshold = st.slider(
        "YOLO detection confidence threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.25,
        step=0.05,
        help="Lower the threshold to allow more possible detections.",
    )

    if uploaded is not None:
        try:
            image = Image.open(uploaded).convert("RGB")
            st.markdown('<div class="section-kicker">INPUT IMAGE</div>', unsafe_allow_html=True)
            st.image(image, caption="Uploaded food image", use_container_width=True)

            if st.button("🚀  Run Hybrid Analysis", use_container_width=True, key="run_analysis"):
                with st.spinner("Loading AI models and analyzing your image..."):
                    yolo_model, cnn_model = load_models()
                    rows, annotated_image = analyze_image(image, yolo_model, cnn_model, threshold)

                st.session_state["hybrid_rows"] = rows
                st.session_state["annotated_image"] = annotated_image
                st.success("Analysis completed.")

        except Exception as error:
            st.error(f"Could not read or analyze this image: {error}")

    if "hybrid_rows" in st.session_state and st.session_state["hybrid_rows"] is not None:
        rows = st.session_state["hybrid_rows"]
        annotated_image = st.session_state["annotated_image"]

        st.markdown("---")
        st.markdown('<div class="section-kicker">AI OUTPUT</div><div class="section-heading">Detection Results</div>', unsafe_allow_html=True)

        if rows:
            left, right = st.columns([1.05, 1], gap="large")
            with left:
                st.markdown("**YOLO object detection**")
                st.image(annotated_image, use_container_width=True)
                image_buffer = io.BytesIO()
                annotated_image.save(image_buffer, format="PNG")
                st.download_button(
                    "⬇️ Download annotated image",
                    data=image_buffer.getvalue(),
                    file_name="foodvision_detection.png",
                    mime="image/png",
                    use_container_width=True,
                )

            with right:
                st.markdown("**YOLO + CNN comparison**")
                for row in rows:
                    status_class = "agree" if row["Agreement"] == "Agree" else "disagree"
                    status_text = "✓ Models agree" if row["Agreement"] == "Agree" else "⚠ Models disagree"
                    st.markdown(
                        f'<div class="result-card"><div class="result-title">Object {row["Object"]}</div><div class="result-line">YOLO: <b>{row["YOLO Prediction"].replace("_", " ").title()}</b> · {row["YOLO Confidence (%)"]}%</div><div class="result-line">CNN: <b>{row["CNN Prediction"].replace("_", " ").title()}</b> · {row["CNN Confidence (%)"]}%</div><div class="{status_class}">{status_text}</div></div>',
                        unsafe_allow_html=True,
                    )

            dataframe = pd.DataFrame(rows)
            st.markdown("**Detailed prediction table**")
            st.dataframe(dataframe, use_container_width=True, hide_index=True)
            st.download_button(
                "⬇️ Download prediction CSV",
                data=dataframe.to_csv(index=False).encode("utf-8"),
                file_name="foodvision_predictions.csv",
                mime="text/csv",
            )
        else:
            st.info("No food objects were detected. Try another image or lower the confidence threshold.")


# ----------------------------- PERFORMANCE -------------------------------
elif page == "Model Performance":
    st.markdown('<div class="section-kicker">MODEL EVALUATION</div><div class="section-heading">Model Performance</div>', unsafe_allow_html=True)

    st.markdown("### YOLO11n · Object Detection")
    yolo_cols = st.columns(3)
    for col, label, value in zip(yolo_cols, ["Precision", "Recall", "mAP50"], ["75.72%", "57.18%", "67.12%"]):
        with col:
            st.metric(label, value)

    st.markdown("### MobileNetV3-Small · CNN Classification")
    cnn_cols = st.columns(3)
    for col, label, value in zip(cnn_cols, ["Test Accuracy", "Macro F1", "Weighted F1"], ["78.95%", "78.14%", "79.96%"]):
        with col:
            st.metric(label, value)

    st.info(
        "Evaluation note: CNN test accuracy was measured using ground-truth object crops. "
        "It is not the end-to-end accuracy of the complete YOLO + CNN pipeline."
    )
    st.markdown("""
    <div class="panel">
      <div class="feature-title">How to read these results</div>
      <div class="feature-copy">
        <b>YOLO metrics</b> measure how well the detector locates food objects in full images.
        <br><b>CNN metrics</b> measure classification performance on cropped, ground-truth food objects.
        These are separate evaluations and should not be interpreted as one combined accuracy score.
      </div>
    </div>
    """, unsafe_allow_html=True)


# -------------------------------- ABOUT ------------------------------------
elif page == "About":
    st.markdown('<div class="section-kicker">THE PROJECT</div><div class="section-heading">About FoodVision AI</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="panel">
      <div class="feature-icon">🍔</div>
      <div class="feature-title">A hybrid food recognition system</div>
      <div class="feature-copy">FoodVision AI combines two deep-learning models to detect and classify selected fast-food categories from an uploaded image.</div>
      <br>
      <div class="feature-title">AI Architecture</div>
      <div class="feature-copy"><b>YOLO11n</b> detects and localizes food objects with bounding boxes.</div>
      <div class="feature-copy"><b>MobileNetV3-Small</b> classifies each detected image crop.</div>
      <br>
      <div class="feature-title">Dataset</div>
      <div class="feature-copy">UECFoodPixComplete · 8 selected food categories.</div>
      <br>
      <div class="feature-title">Technology Stack</div>
      <div class="feature-copy">Python · PyTorch · Ultralytics · Streamlit · Pillow · Pandas</div>
    </div>
    """, unsafe_allow_html=True)


# -------------------------------- FOOTER -----------------------------------
st.markdown("---")
st.markdown(
    '<div style="text-align:center;color:#8191aa;font-size:12px;padding:4px 0 12px;">FOODVISION AI &nbsp;·&nbsp; HYBRID FOOD RECOGNITION SYSTEM</div>',
    unsafe_allow_html=True,
)
