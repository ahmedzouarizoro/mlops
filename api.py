
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from model_pipeline import load_model

app = FastAPI(title="Diabetes Readmission Prediction API")

model = load_model("model_new.joblib")


class Patient(BaseModel):
    features: dict


@app.get("/")
def home():
    return {"message": "Diabetes Prediction API is running"}


@app.post("/predict")
def predict(patient: Patient):
    df = pd.DataFrame([patient.features])

    prediction = int(model.predict(df)[0])
    probabilities = model.predict_proba(df)[0].tolist()

    return {
        "prediction": prediction,
        "probabilities": probabilities
    }
