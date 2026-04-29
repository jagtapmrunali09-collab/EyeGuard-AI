import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np

MODEL_PATH = r"C:\Users\Mrunali\Downloads\archive\main\model.pth"
CLASSES = ['Cataract', 'Diabetic Retinopathy', 'Glaucoma', 'Normal']

st.title("👁️ EyeGuard AI - Eye Disease Classifier")

@st.cache_resource
def load_model():
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 4)
    model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
    model.eval()
    return model

st.write("Loading model...")
model = load_model()
st.write("Model loaded! Upload an image below.")

uploaded = st.file_uploader("Upload Retinal Image", type=["jpg","jpeg","png"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded Image", width=300)
    
    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    
    img_tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        out = model(img_tensor)
        probs = torch.softmax(out, dim=1)[0].numpy()
    
    pred = CLASSES[np.argmax(probs)]
    conf = np.max(probs) * 100
    
    st.success(f"Prediction: {pred}")
    st.info(f"Confidence: {conf:.1f}%")
    
    for i, cls in enumerate(CLASSES):
        st.progress(float(probs[i]), text=f"{cls}: {probs[i]*100:.1f}%")