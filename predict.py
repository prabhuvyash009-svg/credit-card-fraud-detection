import joblib
import pandas as pd

# Load saved model and scaler
model = joblib.load("fraud_model.pkl")
scaler = joblib.load("fraud_scaler.pkl")

# Example transaction
transaction = pd.DataFrame(
    [[0] * 30],
    columns=[
        "Time",
        *[f"V{i}" for i in range(1, 29)],
        "Amount"
    ]
)

# Scale transaction
transaction_scaled = scaler.transform(transaction)

# Predict
prediction = model.predict(transaction_scaled)

probability = model.predict_proba(transaction_scaled)[0][1]

print("Prediction:", prediction[0])
print("Fraud probability:", probability)