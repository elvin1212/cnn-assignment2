from fastapi import FastAPI, File, UploadFile, HTTPException
from app.classifier import CIFAR10Classifier

app = FastAPI(title="CIFAR-10 CNN Classifier API")

classifier = CIFAR10Classifier('cnn_model.pth')

@app.get("/")
def read_root():
    return {
        "message": "CIFAR-10 CNN Classifier API",
        "endpoints": {
            "/": "This welcome message",
            "/predict": "POST - Upload an image for classification",
            "/docs": "Interactive API documentation"
        }
    }

@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        image_bytes = await file.read()
        result = classifier.predict(image_bytes)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.get("/health")
def health_check():
    return {"status": "healthy"}
