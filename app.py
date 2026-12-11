import os
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image
import streamlit as st
from gradcam import make_gradcam_heatmap

# Page Config
st.set_page_config(page_title="CanScan", page_icon="🩺", layout="centered")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "skin_densenet121_weighted.h5")

@st.cache_resource
def load_ai_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_ai_model()

IMAGE_SIZE = (224, 224)
THRESHOLD = 0.44

st.title("🩺 CanScan: Skin Cancer Detection System")
st.write("Upload a skin lesion image to get prediction and Grad-CAM heatmap.")

uploaded_file = st.file_uploader("Choose a skin lesion image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    original = Image.open(uploaded_file).convert("RGB")
    
    # Preprocess
    image = original.resize(IMAGE_SIZE)
    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    with st.spinner("Analyzing image and generating Grad-CAM..."):
        probability = float(model.predict(image_array, verbose=0)[0][0])
        
        # Logic
        if probability >= THRESHOLD:
            prediction = "Malignant / High-Risk"
            confidence = probability
        else:
            prediction = "Benign"
            confidence = 1 - probability

        # Generate Grad-CAM
        heatmap = make_gradcam_heatmap(image_array, model)
        heatmap_resized = cv2.resize(heatmap, (original.width, original.height))
        heatmap_uint8 = np.uint8(255 * heatmap_resized)
        colored_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

        # Convert to BGR then back to RGB for Streamlit
        original_bgr = cv2.cvtColor(np.array(original), cv2.COLOR_RGB2BGR)
        overlay = cv2.addWeighted(original_bgr, 0.6, colored_heatmap, 0.4, 0)
        overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

    # Display images
        # Display images
        # Display images using simple markdown/HTML to avoid Streamlit ASGI bugs
    col1, col2 = st.columns(2)
    with col1:
        st.write("Uploaded Image")
        st.image(original)
    with col2:
        st.write("Grad-CAM Heatmap")
        # Ensure it's a PIL image for st.image
        overlay_pil = Image.fromarray(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        st.image(overlay_pil)

    st.markdown("---")
    st.subheader("📋 Analysis Results")
    st.write(f"**Raw probability: {probability:.6f}**")
    
    if prediction == "Malignant / High-Risk":
        st.error(f"**Prediction:** {prediction}")
    else:
        st.success(f"**Prediction:** {prediction}")

    st.write(f"- **Confidence:** {confidence * 100:.2f}%")
    st.write(f"- **Malignant Probability:** {probability * 100:.2f}%")