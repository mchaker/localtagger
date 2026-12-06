"""Kaloscope artist-style classification endpoint."""

from fastapi import APIRouter, Depends, File, Query, UploadFile

from app.backends.kaloscope import MODEL_NAME
from app.deps import get_manager
from app.image_utils import load_image_from_bytes
from app.manager import ModelManager
from app.schemas import KaloscopeResponse

router = APIRouter()


@router.post("/kaloscope/infer", response_model=KaloscopeResponse)
async def kaloscope_infer(
    file: UploadFile = File(...),
    top_k: int = Query(10, ge=1, le=50, description="Number of top artist matches to return"),
    manager: ModelManager = Depends(get_manager),
):
    print(f"POST /kaloscope/infer: top_k={top_k}", flush=True)
    image = load_image_from_bytes(await file.read())
    await manager.ensure_kaloscope_loaded()
    # Off the event loop, so other requests are served while this one runs.
    artists = await manager.run_inference(manager.kaloscope.infer, image, top_k=top_k)
    return KaloscopeResponse(artists=artists, model=MODEL_NAME)
