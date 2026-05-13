"""
Leaf Disease pillar routes.

Endpoints:
    POST  /leaf/predict/image     — full 3-stage pipeline, returns JSON + JPEG
    GET   /leaf/predict/result    — fetch the 4-panel result image (JPEG)
    POST  /leaf/chat              — multi-turn plant disease chatbot
    GET   /leaf/diseases          — list of 15 detectable diseases
    GET   /leaf/health            — readiness summary
"""
from __future__ import annotations
import io
import time
from typing import List

from fastapi import APIRouter, HTTPException, UploadFile, File
from fastapi.responses import Response
from PIL import Image, UnidentifiedImageError

from core.config import MAX_UPLOAD_MB
from models.leaf_disease import ml_service, llm_service
from schemas.leaf_disease import (
    LeafDiagnosis, LeafChatRequest, LeafChatResponse, LeafHealth,
)

router = APIRouter(prefix="/leaf", tags=["Leaf Disease"])
_MAX_BYTES = MAX_UPLOAD_MB * 1024 * 1024

# In-memory cache for the last result image per worker process
# (Flutter fetches it separately after the JSON response)
_last_result_jpeg: bytes | None = None
_last_gradcam_jpeg: bytes | None = None


@router.get("/health", response_model=LeafHealth)
def health():
    ml_ok  = ml_service.is_available()
    llm_ok = llm_service.is_available()
    diseases: List[str] = []
    if ml_ok:
        diseases = [n.replace('_', ' ') for n in ml_service.CLASS_NAMES]
    return LeafHealth(
        pillar="leaf_disease",
        ml_available=ml_ok,
        llm_available=llm_ok,
        diseases=diseases,
    )


@router.get("/diseases")
def list_diseases():
    return {"diseases": [n.replace('_', ' ') for n in ml_service.CLASS_NAMES]}


@router.post("/predict/image", response_model=LeafDiagnosis)
async def predict_image(
    image: UploadFile = File(..., description="JPEG/PNG of a plant leaf"),
):
    """
    3-stage pipeline: MobileNetV2 → Grad-CAM → U-Net.
    Returns diagnosis JSON. The 4-panel result image can be fetched
    separately from GET /leaf/predict/result.
    Triage is auto-generated via Groq in the background.
    """
    global _last_result_jpeg, _last_gradcam_jpeg

    if not ml_service.is_available():
        raise HTTPException(503, "Leaf disease models not present.")

    raw = await image.read()
    if len(raw) > _MAX_BYTES:
        raise HTTPException(413, f"File too large. Max {MAX_UPLOAD_MB} MB.")

    try:
        pil = Image.open(io.BytesIO(raw)).convert('RGB')
    except UnidentifiedImageError:
        raise HTTPException(400, "Not a valid image.")

    t0 = time.time()
    try:
        result = ml_service.predict(pil)
    except Exception as e:
        raise HTTPException(500, f"Inference failed: {type(e).__name__}: {e}")

    _last_result_jpeg  = result['result_jpeg']
    _last_gradcam_jpeg = result['gradcam_jpeg']

    # Auto-triage
    triage = llm_service.triage_from_diagnosis(
        result['disease'],
        result['confidence'],
        result['infection_pct'],
    )

    return LeafDiagnosis(
        disease=result['disease'],
        disease_display=result['disease_display'],
        confidence=result['confidence'],
        infection_pct=result['infection_pct'],
        unet_confidence=result['unet_confidence'],
        triage=triage,
        inference_time_ms=int((time.time() - t0) * 1000),
    )


@router.get("/predict/result")
def get_result_image():
    """Returns the 4-panel result JPEG from the last prediction."""
    if _last_result_jpeg is None:
        raise HTTPException(404, "No prediction has been made yet.")
    return Response(content=_last_result_jpeg, media_type="image/jpeg")


@router.get("/predict/gradcam")
def get_gradcam_image():
    """Returns the Grad-CAM overlay JPEG from the last prediction."""
    if _last_gradcam_jpeg is None:
        raise HTTPException(404, "No prediction has been made yet.")
    return Response(content=_last_gradcam_jpeg, media_type="image/jpeg")


@router.post("/chat", response_model=LeafChatResponse)
def chat(req: LeafChatRequest):
    if not req.messages:
        raise HTTPException(400, "messages must not be empty.")
    if req.messages[-1].role != "user":
        raise HTTPException(400, "Last message must be from the user.")
    history = [m.model_dump() for m in req.messages]
    reply = llm_service.chat(history)
    return LeafChatResponse(reply=reply, llm_available=llm_service.is_available())
