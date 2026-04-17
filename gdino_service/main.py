"""GDino_Service — FastAPI app for Grounding DINO (± CLIP) inference.

Runs on port 8003.
"""

import base64
import io
import logging
import sys
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException
from PIL import Image

# Shared schemas (parent directory)
sys.path.insert(0, "..")
from shared.schemas import ErrorResponse, GDinoRequest, GDinoResponse  # noqa: E402

from inference import (  # noqa: E402
    count_image,
    download_gdino_weights,
    load_clip_model,
    load_gdino_model,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: download weights, load GroundingDINO and CLIP models."""
    try:
        download_gdino_weights()
        app.state.gdino_model = load_gdino_model()
        clip_model, clip_preprocess = load_clip_model()
        app.state.clip_model = clip_model
        app.state.clip_preprocess = clip_preprocess
    except Exception as exc:
        logger.error("Failed to load models: %s", exc, exc_info=True)
        sys.exit(1)
    yield


app = FastAPI(title="GDino_Service", lifespan=lifespan)


@app.post("/infer", response_model=GDinoResponse, responses={400: {"model": ErrorResponse}})
async def infer(request: GDinoRequest):
    """Run Grounding DINO (± CLIP) inference on the provided image."""
    # Decode base64 → PIL Image
    try:
        image_bytes = base64.b64decode(request.image_b64)
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Không thể đọc ảnh từ base64. Vui lòng gửi ảnh JPEG/PNG hợp lệ.",
        )

    # Inference
    result = count_image(
        gdino_model=app.state.gdino_model,
        clip_model=app.state.clip_model,
        clip_preprocess=app.state.clip_preprocess,
        image=image,
        query=request.object_name,
        use_clip=request.use_clip,
    )

    return GDinoResponse(
        count=result["count"],
        bboxes=result["bboxes"],
        scores=result["scores"],
        time_ms=result["time_ms"],
        clip_removed=result["clip_removed"],
    )


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8003)
