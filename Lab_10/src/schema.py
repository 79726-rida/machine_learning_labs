from typing import List

from pydantic import BaseModel


class PredictRequest(BaseModel):
    pixels: List[float]


class PredictResponse(BaseModel):
    probabilities: List[float]
    predicted_class: int
    predicted_label: str
    confidence: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
