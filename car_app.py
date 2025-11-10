from fastapi import FastAPI, UploadFile, File
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import uvicorn
import shutil
import os
from pymongo import MongoClient
from datetime import datetime

# Initialize FastAPI
app = FastAPI()

# Load the trained ResNet model
model_path = "best_resnet_car_classifier.h5"
model = load_model(model_path)

# Define image size (should match training input size)
img_size = (128, 128)

# MongoDB connection (Replace with your MongoDB Atlas URI)
client = MongoClient("mongodb+srv://gurushankar:gurushankar123@cluster0.fxjlf.mongodb.net/?retryWrites=true&w=majority&appName=Cluster0")
db = client["car_classifier"]
collection = db["car_predictions"]

# Directory to save uploaded images
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Prediction function
def predict_image(image_path):
    img = load_img(image_path, target_size=img_size)
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0  # Normalize

    prediction = model.predict(img_array)[0][0]
    class_label = "Car" if prediction > 0.5 else "Not Car"
    confidence = float(prediction if prediction > 0.5 else 1 - prediction)

    return class_label, confidence

# FastAPI Endpoint for Image Classification
@app.post("/predict/")
async def classify_image(file: UploadFile = File(...)):
    # Save uploaded image
    file_path = f"{UPLOAD_DIR}/{file.filename}"
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Get prediction
    class_label, confidence = predict_image(file_path)

    # Store in MongoDB
    result = {
        "filename": file.filename,
        "prediction": class_label,
        "confidence": confidence,
        "timestamp": datetime.utcnow()
    }
    collection.insert_one(result)

    return {"filename": file.filename, "prediction": class_label, "confidence": confidence}

# Run the FastAPI server
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
