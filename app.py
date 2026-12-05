import os
import json
import io

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np

from PIL import Image
from ultralytics import YOLO
from torchvision import models, transforms


st.set_page_config(page_title="FoodVision AI", page_icon="🍔", layout="wide", initial_sidebar_state="expanded")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
with open(os.path.join(MODEL_DIR, "config.json")) as f:
    config = json.load(f)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:'Inter',sans-serif}
.stApp {background:radial-gradient(ellipse at top right,#202b43 0%,#101827 45%,#0b1120 100%);color:#f5f7fb}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#151e30,#0c1423);border-right:1px solid #344158}
[data-testid="stSidebar"] * {color:#f5f7fb}
h1,h2,h3 {color:#fff!important;font-weight:800!important}
p,label {color:#c5cede}
.hero {background:linear-gradient(115deg,#202d45,#192238 55%,#39251f);border:1px solid #46536c;border-radius:22px;padding:30px;margin-bottom:22px}
.hero-title {font-size:42px;font-weight:800;letter-spacing:-1.5px;color:white}
.hero-title span {color:#ff9b25}
.hero-sub {color:#c4cede;font-size:16px}
.metric-card {background:linear-gradient(145deg,#202d45,#182237);border:1px solid #34445e;border-radius:17px;padding:20px;min-height:115px}
.metric-label {color:#b9c5d8;font-size:13px}
.metric-value {color:#fff;font-size:29px;font-weight:800;margin-top:7px}
.panel {background:rgba(28,40,61,.85);border:1px solid #34445e;border-radius:18px;padding:22px;margin-bottom:18px}
.small-muted {color:#aab7cb;font-size:13px}
.stButton>button {background:linear-gradient(90deg,#ff8a18,#ffb51f);color:#151a24;border:0;border-radius:12px;font-weight:800;min-height:45px;transition:.2s ease}
.stButton>button:hover {background:linear-gradient(90deg,#ffb51f,#ff8a18);color:#111827;transform:translateY(-2px)}
.stDownloadButton>button {background:#263751;color:white;border:1px solid #53647e;border-radius:10px}
hr {border-color:#34445e}
[data-testid="stFileUploader"] {background:#1b2940;border:1px dashed #657792;border-radius:14px;padding:12px}
footer {visibility:hidden}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    yolo = YOLO(os.path.join(MODEL_DIR, "best_yolo.pt"))
    cnn = models.mobilenet_v3_small(weights=None)
    cnn.classifier[3] = nn.Linear(cnn.classifier[3].in_features, 8)
    state = torch.load(os.path.join(MODEL_DIR, "best_cnn.pth"), map_location=DEVICE, weights_only=True)
    cnn.load_state_dict(state)
    cnn.to(DEVICE)
    cnn.eval()
    return yolo, cnn

@st.cache_resource
def get_transform():
    return transforms.Compose([
        transforms.Resize((224,224)), transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406],std=[0.229,0.224,0.225])
    ])

def analyze_image(image, yolo_model, cnn_model, threshold):
    image_rgb = image.convert("RGB")
    results = yolo_model.predict(source=image_rgb,imgsz=640,conf=threshold,verbose=False)[0]
    rows=[]
    transform=get_transform()
    for index,box in enumerate(results.boxes):
        x1,y1,x2,y2=map(int,box.xyxy[0].tolist())
        x1=max(0,x1); y1=max(0,y1); x2=min(image_rgb.width,x2); y2=min(image_rgb.height,y2)
        crop=image_rgb.crop((x1,y1,x2,y2))
        if crop.width==0 or crop.height==0: continue
        tensor=transform(crop).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            probs=F.softmax(cnn_model(tensor),dim=1)[0]
        cnn_conf,cnn_idx=probs.max(dim=0)
        yolo_idx=int(box.cls.item())
        rows.append({
            "Object":index+1,
            "YOLO Prediction":config["yolo_classes"][yolo_idx],
            "YOLO Confidence (%)":round(float(box.conf.item())*100,2),
            "CNN Prediction":config["cnn_classes"][cnn_idx.item()],
            "CNN Confidence (%)":round(float(cnn_conf.item())*100,2),
            "Agreement":"Agree" if config["yolo_classes"][yolo_idx]==config["cnn_classes"][cnn_idx.item()] else "Disagree"
        })
    annotated_bgr=results.plot()
    return rows,Image.fromarray(annotated_bgr[:,:,::-1])

with st.sidebar:
    st.markdown("""<div style="text-align:center;padding:18px 5px"><div style="font-size:55px">👨‍🍳</div><div style="font-size:25px;font-weight:800">Food<span style="color:#ff9b25">Vision AI</span></div><div style="font-size:12px;color:#aab7cb">Smart Food Recognition</div></div><hr>""",unsafe_allow_html=True)
    page=st.radio("NAVIGATION",["🏠 Dashboard","🔍 Analyze Food","📊 Model Performance","ℹ️ About"],label_visibility="collapsed",key="main_navigation")
    st.markdown("---")
    st.markdown("### 🧠 AI Models")
    st.success("YOLO11n • Ready")
    st.success("MobileNetV3 • Ready")
    st.markdown("<div class='small-muted'>FoodVision AI · Hybrid Recognition System</div>",unsafe_allow_html=True)

st.markdown("""<div class="hero"><div class="hero-title">FoodVision <span>AI</span></div><div style="font-size:18px;font-weight:700;color:#ffad35">Detect · Recognize · Explore</div><p class="hero-sub">Advanced hybrid AI for fast-food object detection and classification.</p><span style="background:#17442f;color:#70e6a2;padding:7px 13px;border-radius:20px;font-size:12px">● AI MODELS READY</span></div>""",unsafe_allow_html=True)

if page=="🏠 Dashboard":
    st.subheader("Your AI Dashboard")
    c1,c2,c3=st.columns(3)
    for col,label,value in [(c1,"🍔 TOTAL FOOD CLASSES","08"),(c2,"🎯 YOLO TEST mAP50","67.12%"),(c3,"🧠 CNN TEST ACCURACY","78.95%")]:
        with col: st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>',unsafe_allow_html=True)
    st.markdown("### ✨ Explore FoodVision AI")
    left,right=st.columns([1.1,1])
    with left:
        st.markdown('<div class="panel">',unsafe_allow_html=True)
        st.markdown("### 🔍 Analyze Your Food")
        st.write("Upload a food image and let our hybrid AI models detect and classify the food objects.")
        if st.button("Start Food Analysis",use_container_width=True):
            st.session_state["main_navigation"]="🔍 Analyze Food"
            st.rerun()
        st.markdown("</div>",unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel">',unsafe_allow_html=True)
        st.markdown("### ⚡ Powered by Hybrid AI")
        st.write("**YOLO11n:** Locates food objects.")
        st.write("**MobileNetV3:** Classifies each detected crop.")
        st.write("**Hybrid results:** Compares both predictions.")
        st.markdown("</div>",unsafe_allow_html=True)
    st.markdown("### 🍟 Supported Food Categories")
    categories=["🍔 Hamburger","🍕 Pizza","🥪 Sandwiches","🥟 Croquette","🌭 Sausage","🍗 Fried Chicken","🌭 Hot Dog","🍟 French Fries"]
    cols=st.columns(4)
    for i,category in enumerate(categories):
        with cols[i%4]: st.markdown(f'<div class="metric-card" style="text-align:center;margin-bottom:12px"><div style="font-size:16px;font-weight:700">{category}</div></div>',unsafe_allow_html=True)

elif page=="🔍 Analyze Food":
    st.subheader("🔍 Analyze Your Food")
    st.write("Upload a JPG, JPEG or PNG image to begin hybrid recognition.")
    uploaded=st.file_uploader("Choose a food image",type=["jpg","jpeg","png"])
    threshold=st.slider("YOLO Detection Confidence Threshold",min_value=.10,max_value=.90,value=.25,step=.05)
    if uploaded:
        image=Image.open(uploaded).convert("RGB")
        st.markdown("### Your Uploaded Image")
        st.image(image,use_container_width=True)
        if st.button("🚀 Analyze Food Image",use_container_width=True):
            try:
                with st.spinner("AI is detecting and classifying food..."):
                    yolo_model,cnn_model=load_models()
                    rows,annotated=analyze_image(image,yolo_model,cnn_model,threshold)
                st.session_state["hybrid_rows"]=rows
                st.session_state["annotated_image"]=annotated
                st.success("Analysis completed!")
            except Exception as e: st.error(f"Analysis failed: {e}")
    if "hybrid_rows" in st.session_state:
        rows=st.session_state["hybrid_rows"]
        annotated=st.session_state["annotated_image"]
        st.markdown("---")
        st.subheader("📊 Detection Results")
        left,right=st.columns([1.2,1])
        with left:
            st.markdown("### YOLO Detection")
            st.image(annotated,use_container_width=True)
            image_bytes=io.BytesIO()
            annotated.save(image_bytes,format="PNG")
            st.download_button("⬇️ Download Annotated Image",data=image_bytes.getvalue(),file_name="foodvision_detection.png",mime="image/png",use_container_width=True)
        with right:
            st.markdown("### Hybrid Prediction Summary")
            if rows:
                for row in rows:
                    with st.container(border=True):
                        st.markdown(f"**Object {row['Object']}**")
                        st.write(f"YOLO: **{row['YOLO Prediction']}** ({row['YOLO Confidence (%)']}%)")
                        st.write(f"CNN: **{row['CNN Prediction']}** ({row['CNN Confidence (%)']}%)")
                        st.success("✓ Models agree") if row["Agreement"]=="Agree" else st.warning("⚠ Models disagree")
                df=pd.DataFrame(rows)
                st.download_button("⬇️ Download Prediction CSV",data=df.to_csv(index=False).encode("utf-8"),file_name="foodvision_predictions.csv",mime="text/csv",use_container_width=True)
            else: st.info("No food objects detected. Try another image or lower the confidence threshold.")

elif page=="📊 Model Performance":
    st.subheader("📊 Model Performance")
    st.markdown("### YOLO11n — Object Detection")
    c1,c2,c3=st.columns(3); c1.metric("Precision","75.72%"); c2.metric("Recall","57.18%"); c3.metric("mAP50","67.12%")
    st.markdown("### MobileNetV3 — CNN Classification")
    c1,c2,c3=st.columns(3); c1.metric("Test Accuracy","78.95%"); c2.metric("Macro F1","78.14%"); c3.metric("Weighted F1","79.96%")
    st.info("Evaluation note: CNN test accuracy uses ground-truth object crops. It is not the end-to-end accuracy of the complete YOLO + CNN pipeline.")

elif page=="ℹ️ About":
    st.subheader("ℹ️ About FoodVision AI")
    st.markdown("""<div class="panel"><h3>🍔 FoodVision AI</h3><p>FoodVision AI is a hybrid food recognition system combining YOLO11n object detection and MobileNetV3-Small CNN classification.</p><h4>AI Architecture</h4><p><b>YOLO11n:</b> Detects and localizes food objects.</p><p><b>MobileNetV3-Small:</b> Classifies detected image crops.</p><h4>Dataset</h4><p>UECFoodPixComplete — selected 8 food categories.</p><h4>Technology</h4><p>Python · PyTorch · Ultralytics · Streamlit · Pillow</p></div>""",unsafe_allow_html=True)

st.markdown("---")
st.markdown("<div style='text-align:center;color:#91a0b8;font-size:12px'>FoodVision AI · Hybrid Food Recognition System · Built with ❤️ using Streamlit</div>",unsafe_allow_html=True)
