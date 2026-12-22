"""API FastAPI de prédiction des pannes (charge le modèle exporté dans api/model/)."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

DOSSIER_MODELE = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parent / "model"))
SEUIL = float(os.environ.get("SEUIL_DECISION", "0.5"))

logger = logging.getLogger("uvicorn.error")


class Mesures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["L", "M", "H"]
    air_temp: float = Field(gt=0, allow_inf_nan=False, description="Kelvin")
    process_temp: float = Field(gt=0, allow_inf_nan=False, description="Kelvin")
    rot_speed: float = Field(gt=0, allow_inf_nan=False, description="tr/min")
    torque: float = Field(ge=0, allow_inf_nan=False, description="Nm")
    tool_wear: float = Field(ge=0, allow_inf_nan=False, description="minutes")


class Prediction(BaseModel):
    failure: int
    probability: float
    seuil: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.modele = mlflow.sklearn.load_model(str(DOSSIER_MODELE))
    except Exception:
        logger.exception("Modèle impossible à charger depuis %s", DOSSIER_MODELE)
        app.state.modele = None
    yield


app = FastAPI(title="Smart Factory - Prédiction des pannes", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    if request.app.state.modele is None:
        raise HTTPException(503, detail={"status": "error", "model_loaded": False})
    return {"status": "ok", "model_loaded": True}


@app.post("/predict", response_model=Prediction)
def predict(mesures: Mesures, request: Request):
    modele = request.app.state.modele
    if modele is None:
        raise HTTPException(503, detail="Modèle non chargé")
    proba = float(modele.predict_proba(pd.DataFrame([mesures.model_dump()]))[0, 1])
    return Prediction(failure=int(proba >= SEUIL), probability=proba, seuil=SEUIL)
