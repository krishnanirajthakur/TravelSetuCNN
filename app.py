import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
from tf_keras_vis.gradcam import Gradcam
from tf_keras_vis.utils.model_modifiers import ReplaceToLinear
from tf_keras_vis.utils.scores import CategoricalScore
import cv2

# Set page config
st.set_page_config(page_title="Travel Setu One", page_icon="🏛️", layout="wide")

# App title and description
st.title("🏛️ Travel Setu One")
st.write("""
    **A machine learning-based system to democratize architectural knowledge.**

    Upload an image of a monument, and the system will identify its architectural style.
    This demo uses a pre-trained ResNet50 model on ImageNet, so the predictions will be general categories.
    A custom model trained on architectural styles would provide more accurate results.
""")

# Load the pre-trained model
@st.cache_resource
def load_model():
    model = ResNet50(weights='imagenet')
    return model

model = load_model()

# Function to preprocess the image
def preprocess_image(img):
    img = img.resize((224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    return x

# Function to generate Grad-CAM
def get_gradcam(model, img_array, score):
    replace2linear = ReplaceToLinear()
    gradcam = Gradcam(model,
                      model_modifier=replace2linear,
                      clone=True)
    
    # Generate heatmap with GradCAM
    cam = gradcam(score,
                  img_array,
                  penultimate_layer=-1)
    
    cam = cam[0]
    heatmap = np.uint8(cv2.applyColorMap(np.uint8(cam * 255), cv2.COLORMAP_JET))
    return heatmap

# File uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    pil_image = Image.open(uploaded_file).convert('RGB')
    st.image(pil_image, caption='Uploaded Image.', use_column_width=True)

    # Preprocess the image for the model
    img_array = preprocess_image(pil_image)

    # Make prediction
    preds = model.predict(img_array)
    decoded_preds = decode_predictions(preds, top=3)[0]

    st.write("### 🤖 Model Predictions")

    # Placeholder for architectural styles
    architectural_styles = {
        "egyptian_cat": "Ancient Egyptian",
        "dome": "Mughal Architecture",
        "palace": "Gothic Architecture",
        "church": "Dravidian Architecture",
    }

    # Display predictions
    for i, (imagenet_id, label, score) in enumerate(decoded_preds):
        col1, col2 = st.columns([1, 4])
        with col1:
            st.write(f"**Top {i+1}**")
        with col2:
            st.write(f"**Prediction:** {label.replace('_', ' ').title()} ({score:.2f})")
            if label in architectural_styles:
                st.write(f"**Architectural Style:** {architectural_styles[label]}")
            else:
                st.write(f"**Architectural Style:** Not identified in the placeholder list.")

    # Generate and display Grad-CAM
    st.write("### 🔬 Explainable AI (Grad-CAM)")
    st.write("The heatmap below shows the areas of the image that the model focused on for its prediction.")

    # Get the score for the top prediction
    top_pred_index = np.argmax(preds[0])
    score = CategoricalScore([top_pred_index])
    
    # Generate heatmap
    heatmap = get_gradcam(model, img_array, score)

    # Original image for overlay
    original_img = np.array(pil_image.resize((224, 224)))
    
    # Superimpose the heatmap on original image
    superimposed_img = cv2.addWeighted(heatmap, 0.4, original_img, 0.6, 0)

    st.image(superimposed_img, caption='Grad-CAM Heatmap Overlay', use_column_width=True)

st.sidebar.title("About")
st.sidebar.info("""
    This application is a proof-of-concept for **Travel Setu One**, a system to identify architectural styles from images.
    
    **Core Technology:**
    - **Model:** ResNet50 (pre-trained on ImageNet)
    - **Framework:** Streamlit
    - **Explainable AI:** Grad-CAM
    
    **Future Scope:**
    - Train a custom model on a global database of architectural styles.
    - Enhance granularity for sub-category recognition.
    - Integrate with Augmented Reality (AR).
""")
