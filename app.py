import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# =========================================
# PAGE CONFIG
# =========================================
st.set_page_config(
    page_title="Signature Verification Portal",
    page_icon="✍",
    layout="centered"
)

# =========================================
# CUSTOM CSS (Modern UI)
# =========================================
st.markdown("""
<style>
    body {
        background-color: #f5f7fb;
    }

    .main-title {
        font-size: 38px;
        font-weight: 800;
        text-align: center;
        color: #222;
    }

    .sub-text {
        text-align: center;
        font-size: 16px;
        color: #555;
        margin-bottom: 25px;
    }

    .card {
        background: white;
        padding: 25px;
        border-radius: 18px;
        box-shadow: 0px 6px 20px rgba(0,0,0,0.08);
        margin-top: 20px;
    }

    .result-genuine {
        font-size: 22px;
        font-weight: bold;
        color: #1a8f3a;
        text-align: center;
    }

    .result-forged {
        font-size: 22px;
        font-weight: bold;
        color: #d62828;
        text-align: center;
    }

    .confidence-text {
        font-size: 15px;
        text-align: center;
        color: #444;
        margin-top: 10px;
    }

    .footer {
        text-align: center;
        font-size: 13px;
        color: gray;
        margin-top: 30px;
    }
</style>
""", unsafe_allow_html=True)

# =========================================
# HEADER
# =========================================
st.markdown("<div class='main-title'>✍ Signature Forgery Detection</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-text'>Upload a handwritten signature to verify authenticity using Deep Learning (ResNet18).</div>", unsafe_allow_html=True)

# =========================================
# DEVICE SETUP
# =========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================================
# LOAD MODEL
# =========================================
@st.cache_resource
def load_model():
    model = models.resnet18(pretrained=False)

    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(model.fc.in_features, 1)
    )

    model.load_state_dict(torch.load("signature_model.pth", map_location=device))
    model.to(device)
    model.eval()

    return model

model = load_model()

# =========================================
# TRANSFORM
# =========================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# =========================================
# UPLOAD SECTION
# =========================================
st.markdown("<div class='card'>", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "📤 Upload Signature Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    # Display Uploaded Image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Signature Preview", width=320)

    # Preprocess
    img_tensor = transform(image).unsqueeze(0).to(device)

    # Prediction
    with torch.no_grad():
        logits = model(img_tensor).squeeze()
        prob = torch.sigmoid(logits).item()

    # Result Interpretation
    st.markdown("### 🔍 Verification Result")

    if prob >= 0.5:
        st.markdown("<div class='result-forged'>❌ Forged Signature Detected</div>", unsafe_allow_html=True)
        confidence = prob
    else:
        st.markdown("<div class='result-genuine'>✅ Genuine Signature Confirmed</div>", unsafe_allow_html=True)
        confidence = 1 - prob

    # Confidence Bar
    st.markdown("<div class='confidence-text'>Confidence Score</div>", unsafe_allow_html=True)
    st.progress(confidence)

    st.write(f"**Model Confidence:** {confidence*100:.2f}%")

st.markdown("</div>", unsafe_allow_html=True)

# =========================================
# FOOTER
# =========================================
st.markdown("<div class='footer'>Developed for CC7009NI Neural Networks & Deep Learning Coursework</div>", unsafe_allow_html=True)
