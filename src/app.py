from fastapi import FastAPI
import pandas as pd
from pydantic import BaseModel
from src.pipeline.predict_pipeline import PredictPipeline

class TransactionRequest(BaseModel):
    Time: float

    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float

    Amount: float


app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="API for detecting fraudulent credit card transactions.",
    version="1.0.0",
)

predict_pipeline = PredictPipeline()
@app.get("/")
def root():
    return {
        "message": "Credit Card Fraud Detection API is running."
    }
    
@app.post("/predict")
def predict(transaction: TransactionRequest):

    input_data = pd.DataFrame(
        [transaction.model_dump()]
    )

    result = predict_pipeline.predict(
        input_data
    )

    return result