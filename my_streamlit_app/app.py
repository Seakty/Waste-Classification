import streamlit as st 
import torch 
import torch.nn.functional as F 
from PIL import Image 
from torchvision import transforms 
import numpy as np 
from alexnet_model import AlexNetScratch
import os 

st.set_page_config(
    page_title="Trash Classification", 
    layout="wide", 
    page_icon="♻️"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Construct path to the model (one level up from this file)
MODEL_PATH = os.path.join(BASE_DIR, "..", "best_alexnet_model.pt")

CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

# Trained with own Image Normalize values
MEAN = [0.6725372672080994, 0.6388717889785767, 0.6037952303886414]
STD = [0.18004755675792694, 0.1794022172689438, 0.18960657715797424]

# Transform (same as val/test transform) 
TF = transforms.Compose([
    transforms.Resize((224, 224)), 
    transforms.ToTensor(), 
    transforms.Normalize(mean=MEAN, std=STD)
])

# Load Model 
@st.cache_resource
def load_model(): 
    model = AlexNetScratch(num_classes=len(CLASS_NAMES))
    state = torch.load(MODEL_PATH)
    model.load_state_dict(state)
    model.eval()
    return model 

model = load_model()

# UI 
st.title(
    body = "♻️ Trash Image Classification App (6 classes)",
    help = None,
    text_alignment="center",
)

st.markdown(
    "<h5 style='text-align: center;'>Upload an image and the model will predict: cardboard / glass / metal / paper / plastic / trash</h5>", 
    unsafe_allow_html=True
)

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])

topk = st.slider("Top-K results", min_value=1, max_value=len(CLASS_NAMES), value=3)

if uploaded is not None: 
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Uploaded Image", width=500)

    # Preprocess 
    X = TF(img).unsqueeze(0)  # Add batch dimension

    # Predict 
    with torch.no_grad(): 
        logits = model(X)
        probs = F.softmax(logits, dim=1).squeeze(0).numpy()

    pred_idx = int(np.argmax(probs))
    pred_name = CLASS_NAMES[pred_idx]
    pred_conf = probs[pred_idx]

    st.subheader("Prediction Results:")
    st.markdown(f"Predicted Class: **{pred_name}** (confidence: **{pred_conf:.3f}**)")

    # Show top-k 
    st.subheader("Top probabilities")
    top_indices = np.argsort(probs)[::-1][:topk]
    for i in top_indices:
        st.write(f"- {CLASS_NAMES[i]}: {probs[i]:.3f}")

    # Bar chart
    st.subheader("All class probabilities")
    chart_data = {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}
    st.bar_chart(chart_data)
else:
    st.info("Upload an image to start.")