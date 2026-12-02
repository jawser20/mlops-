from fastapi import FastAPI, HTTPException
from model_pipeline import predict
from pathlib import Path
import joblib

app = FastAPI(
    title="jesser - Customer Churn API",
    version="1.0"
)

MODEL_PATH = Path(__file__).resolve().parent / "classifier.joblib"

model = joblib.load(MODEL_PATH)

@app.post("/predict")
def predict_api(features: dict):
    try:
        result = predict(features, model)

        return {"prediction": result}

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )
