from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from model import CLASS_NAMES, get_model
from preprocessing import ValidationError, validate_and_reshape
from schema import HealthResponse, PredictRequest, PredictResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_model()
    yield


app = FastAPI(title="Fashion-MNIST CNN inference service", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health():
    model = get_model()
    return HealthResponse(status="ok", model_loaded=model is not None)


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    try:
        tensor = validate_and_reshape(request.pixels)
    except ValidationError as e:
        return JSONResponse(status_code=400, content={"error": str(e)})

    model = get_model()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        predicted_class = int(torch.argmax(probs).item())
        confidence = float(probs[predicted_class].item())

    return PredictResponse(
        probabilities=[float(p) for p in probs],
        predicted_class=predicted_class,
        predicted_label=CLASS_NAMES[predicted_class],
        confidence=confidence,
    )
