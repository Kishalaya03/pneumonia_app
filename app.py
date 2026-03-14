# ==================================
# app.py - Streamlit Web Application
# ==================================

import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image # Python Imaging Library for handling images
import os

# --- Configuration ---
# IMPORTANT: Make sure this filename exactly matches your downloaded .h5 file!
MODEL_FILENAME = 'pneumonia_detection_model_v2_corrected.h5'

# Construct the absolute path to the model file relative to this script
# os.path.dirname(__file__) gets the directory where app.py is located
MODEL_PATH = os.path.join(os.path.dirname(__file__), MODEL_FILENAME)

IMG_WIDTH, IMG_HEIGHT = 224, 224
# Make sure CLASS_NAMES order matches the training output: {'NORMAL': 0, 'PNEUMONIA': 1}
CLASS_NAMES = ['NORMAL', 'PNEUMONIA']

# Set page configuration for the web app
st.set_page_config(page_title="Pneumonia Detector", layout="wide")

# --- Load the Trained Keras Model ---
# Use Streamlit's caching to load the model only once, improving performance
@st.cache_resource
def load_keras_model(model_path):
    """Loads the pre-trained Keras model."""
    if not os.path.exists(model_path):
        st.error(f"Model file not found at: {model_path}")
        print(f"Error: Model file not found at {model_path}")
        return None
    try:
        model = load_model(model_path)
        print(f"Model '{os.path.basename(model_path)}' loaded successfully.")
        return model
    except Exception as e:
        st.error(f"Error loading Keras model: {e}")
        print(f"Error loading Keras model: {e}")
        return None

# Attempt to load the model when the script runs
model = load_keras_model(MODEL_PATH)

# --- Image Preprocessing Function ---
def preprocess_image(img_pil):
    """
    Takes a PIL Image object, preprocesses it for the model
    (resizes, converts to RGB, normalizes, adds batch dimension).
    """
    try:
        # Ensure image is in RGB format (model expects 3 channels)
        img_pil = img_pil.convert('RGB')
        # Resize image to the target size expected by the model
        img_pil = img_pil.resize((IMG_WIDTH, IMG_HEIGHT))
        # Convert PIL image to NumPy array
        img_array = image.img_to_array(img_pil)
        # Rescale pixel values from [0, 255] to [0, 1] (same as training)
        img_array = img_array / 255.0
        # Expand dimensions to create a batch of 1 image [1, height, width, channels]
        img_array = np.expand_dims(img_array, axis=0)
        return img_array
    except Exception as e:
        st.error(f"Error preprocessing image: {e}")
        print(f"Error preprocessing image: {e}")
        return None

# --- Streamlit Web Application Interface ---

st.title("🩺 Pneumonia Detection from Chest X-rays")
st.markdown("Upload a chest X-ray image (`.jpg`, `.jpeg`, `.png`) and the AI model will predict whether it indicates **Normal** lungs or **Pneumonia**.")

# Display model status
if model is None:
    st.error("🔴 Model could not be loaded. Please ensure the model file is in the correct location and is valid.")
else:
    st.success(f"✅ Model (`{MODEL_FILENAME}`) loaded successfully.")

    # File uploader widget
    uploaded_file = st.file_uploader("Choose an X-ray image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        try:
            # Read the uploaded file into a PIL Image object
            pil_image = Image.open(uploaded_file)

            # Create columns for layout
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Uploaded Image")
                st.image(pil_image, caption=f'Filename: {uploaded_file.name}', use_column_width=True)

            # Preprocess and predict when image is uploaded
            with st.spinner('🔍 Analyzing image...'):
                processed_img = preprocess_image(pil_image)

                if processed_img is not None:
                    # Make prediction using the loaded model
                    prediction = model.predict(processed_img)
                    # The output is a probability (sigmoid activation)
                    prediction_probability = prediction[0][0]

                    # Determine the predicted class based on the probability threshold (0.5)
                    if prediction_probability > 0.5:
                        predicted_class_index = 1 # PNEUMONIA
                        confidence = prediction_probability * 100
                    else:
                        predicted_class_index = 0 # NORMAL
                        confidence = (1 - prediction_probability) * 100

                    predicted_class_name = CLASS_NAMES[predicted_class_index]

                    # Display the prediction results in the second column
                    with col2:
                        st.subheader("Prediction Result")
                        st.metric(label="Predicted Diagnosis", value=predicted_class_name)
                        st.metric(label="Confidence", value=f"{confidence:.2f}%")

                        if predicted_class_name == 'PNEUMONIA':
                            st.error("⚠️ The model predicts **PNEUMONIA**.")
                            st.info("Note: High confidence suggests stronger indication based on model training.")
                        else:
                            st.success("✅ The model predicts **NORMAL**.")
                            st.info("Note: High confidence suggests stronger indication based on model training.")
                else:
                    # Error during preprocessing
                     with col2:
                        st.error("Image preprocessing failed. Cannot make prediction.")

        except Exception as e:
            st.error(f"An unexpected error occurred: {e}")
            print(f"An unexpected error occurred: {e}")

# --- Sidebar Information ---
st.sidebar.header("About This App")
st.sidebar.info(
    "This application uses a Convolutional Neural Network (CNN) based on **ResNet50** (trained via transfer learning) "
    "to classify chest X-ray images as either 'Normal' or indicative of 'Pneumonia'."
    "\n\n**Model Used:** `{}`".format(MODEL_FILENAME)
)
st.sidebar.warning(
    "**Disclaimer:** This tool is for educational and demonstration purposes only. "
    "It is **not** a substitute for professional medical diagnosis. Consult a qualified healthcare provider for any health concerns."
)