from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import joblib
import numpy as np
from PIL import Image
import io
import base64
from pathlib import Path

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Loading model...")
model = joblib.load('svm_rbf_model.joblib')

class ImageData(BaseModel):
    image: Optional[str] = None
    pixels: Optional[List[int]] = None

@app.get("/", response_class=HTMLResponse)
async def get_frontend():
    html_content = Path("index.html").read_text()
    return html_content

@app.post("/predict")
async def predict(data: ImageData):
    try:
        if data.pixels is not None:
            if len(data.pixels) != 784:
                raise ValueError("Expected 784 pixels")
            img_flattened = np.array(data.pixels, dtype=np.int64).reshape(1, -1)
        else:
            if not data.image:
                raise ValueError("No image or pixels provided")

            # Remove the data URL prefix
            image_base64 = data.image.split(",")[1]
            image_bytes = base64.b64decode(image_base64)

            # Open image and convert to grayscale
            img = Image.open(io.BytesIO(image_bytes)).convert('L')

            # MNIST images are 28x28. Resize the canvas drawing to match.
            img = img.resize((28, 28))

            # Convert to numpy array
            img_array = np.array(img)

            # Invert colors (Canvas is black-on-white, MNIST is white-on-black)
            img_array = 255 - img_array

            # Flatten the 28x28 array to 1D array of 784 pixels
            img_flattened = img_array.reshape(1, -1)

        # Make prediction
        prediction = model.predict(img_flattened)[0]

        return {"prediction": str(prediction)}
    except Exception as e:
        return {"error": str(e)}