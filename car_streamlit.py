import streamlit as st
import requests
from PIL import Image
import io

# FastAPI server URL
FASTAPI_URL = "http://127.0.0.1:8000/predict/"

# Streamlit UI
st.title("🚗 Car vs. Non-Car Image Classifier")

# File uploader
uploaded_file = st.file_uploader("Upload an image...", type=["jpg", "png", "jpeg"])

# Show uploaded image
if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Prediction button
    if st.button("Predict 🚀"):
        # Send image to FastAPI for prediction
        files = {"file": uploaded_file.getvalue()}
        response = requests.post(FASTAPI_URL, files=files)

        # Display the result
        if response.status_code == 200:
            result = response.json()
            st.success(f"Prediction: {result['prediction']}")
            st.info(f"Confidence: {result['confidence']:.2f}")
        else:
            st.error("Error in prediction. Please try again!")
