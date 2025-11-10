# Car Classification API

A FastAPI-based application that classifies images as "Car" or "Not Car" using a ResNet50 model.

## Requirements

- Python 3.8 - 3.11 (recommended: Python 3.10)
- MongoDB Atlas account
- Sufficient disk space (~2GB for dependencies)

## Installation

1. Create and activate virtual environment:

```bash
# Windows (CMD)
python -m venv .venv
.venv\Scripts\activate

# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Linux/Mac
python -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Project Structure

```
resnet50_car_notcar_app/
├── car_app.py           # FastAPI application
├── requirements.txt     # Project dependencies
├── uploads/            # Directory for uploaded images
└── best_resnet_car_classifier.h5  # Trained model
```

## Usage

1. Start the FastAPI server:
```bash
uvicorn car_app:app --reload
```

2. Access the API:
- API documentation: http://localhost:8000/docs
- Alternative docs: http://localhost:8000/redoc

## API Endpoints

### POST /predict/
Accepts an image file and returns classification results:
- Prediction (Car/Not Car)
- Confidence score
- Filename

Example response:
```json
{
    "filename": "car.jpg",
    "prediction": "Car",
    "confidence": 0.95
}
```

## MongoDB Integration

The application stores all predictions in MongoDB Atlas. Ensure you have the correct connection string in `car_app.py`.

## Notes

- The model accepts images of size 128x128 pixels
- Supported image formats: JPG, PNG
- Images are automatically resized during processing
- All predictions are stored in MongoDB for future reference

## Troubleshooting

If you encounter any issues:
1. Ensure Python version compatibility
2. Verify MongoDB connection string
3. Check if all dependencies are installed correctly
4. Ensure the model file exists in the correct location
