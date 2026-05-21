from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI()

# Load trained model
model = joblib.load("model.pkl")

@app.get("/")
def root():
    return {
        "message": "Predictive Analytics API is running"
    }

@app.post("/predict")
def predict(data: dict):

    temperature = data["temperature"]
    pressure = data["pressure"]

    input_data = pd.DataFrame({
        "temperature": [temperature],
        "pressure": [pressure]
    })

    prediction = model.predict(input_data)[0]

    result = "FAILURE RISK" if prediction == 1 else "NORMAL"

    return {
        "prediction": int(prediction),
        "status": result
    }