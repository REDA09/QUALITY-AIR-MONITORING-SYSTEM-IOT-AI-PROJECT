from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

# Charger le modèle et le scaler
model = joblib.load("modele.pkl")
scaler = joblib.load("scaler.pkl")

# Mapping des labels (optionnel si encodés)
label_map = {0: "Mauvaise", 1: "Moyenne", 2: "Bonne"}

app = FastAPI()

# Définir les 6 variables d'entrée
class SensorData(BaseModel):
    CO_GT: float
    NO2_GT: float
    NOx_GT: float
    T: float
    RH: float
    AH: float

@app.post("/predict")
def predict(data: SensorData):
    input_array = np.array([[data.CO_GT, data.NO2_GT, data.NOx_GT, data.T, data.RH, data.AH]])
    input_scaled = scaler.transform(input_array)
    prediction = model.predict(input_scaled)[0]
    label = label_map.get(prediction, "Inconnu")
    return {"qualite_air": label}
