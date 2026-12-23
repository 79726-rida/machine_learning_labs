import time
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from model import CLASS_NAMES, get_model
from preprocessing import ValidationError, validate_and_reshape
from request_log import log_request
from schema import HealthResponse, PredictRequest, PredictResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_model()
    yield


app = FastAPI(title="Fashion-MNIST CNN inference service", lifespan=lifespan)


def predict_and_log(pixels):
    """Shared by the /predict endpoint and the drift-simulation script, so
    both go through the same validation/inference/logging path."""
    tensor = validate_and_reshape(pixels)  # raises ValidationError

    model = get_model()
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        predicted_class = int(torch.argmax(probs).item())
        confidence = float(probs[predicted_class].item())
    latency_ms = (time.perf_counter() - t0) * 1000

    log_request(pixels, predicted_class, confidence, latency_ms)

    return {
        "probabilities": [float(p) for p in probs],
        "predicted_class": predicted_class,
        "predicted_label": CLASS_NAMES[predicted_class],
        "confidence": confidence,
    }


@app.get("/health", response_model=HealthResponse)
def health():
    model = get_model()
    return HealthResponse(status="ok", model_loaded=model is not None)


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    try:
        result = predict_and_log(request.pixels)
    except ValidationError as e:
        return JSONResponse(status_code=400, content={"error": str(e)})
    return PredictResponse(**result)
