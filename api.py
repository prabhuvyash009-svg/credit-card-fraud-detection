
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import numpy as np

# Load trained ML artifacts
model = joblib.load("fraud_model.pkl")
scaler = joblib.load("fraud_scaler.pkl")

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Machine Learning API for detecting fraudulent transactions",
    version="1.0.0"
)


class TransactionInput(BaseModel):
    features: list[float] = Field(
        description="Exactly 30 transaction features in training order",
        min_length=30,
        max_length=30
    )


@app.get("/")
def home():
    return {
        "message": "Fraud Detection API is running!",
        "status": "online"
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/predict")
def predict_fraud(transaction: TransactionInput):

    try:
        # Convert input into a 2D array
        input_data = np.array(
            transaction.features
        ).reshape(1, -1)

        # Scale input using the saved scaler
        scaled_data = scaler.transform(input_data)

        # Predict class
        prediction = int(model.predict(scaled_data)[0])

        # Get probability for fraud class (class 1)
        fraud_index = list(model.classes_).index(1)
        fraud_probability = float(
            model.predict_proba(scaled_data)[0][fraud_index]
        )

        return {
            "prediction": prediction,
            "result": (
                "Fraudulent Transaction"
                if prediction == 1
                else "Legitimate Transaction"
            ),
            "fraud_probability": round(fraud_probability, 4)
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
