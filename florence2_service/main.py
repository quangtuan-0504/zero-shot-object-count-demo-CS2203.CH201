"""Florence2_Service — FastAPI app for Florence-2 inference.

Runs on port 8002.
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
from shared.schemas import ErrorResponse, Florence2Request, Florence2Response  # noqa: E402

from inference import load_florence2_model, predict_florence2  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: load Florence-2 model and processor."""
    try:
        model, processor = load_florence2_model()
        app.state.model = model
        app.state.processor = processor
    except Exception as exc:
        logger.error("Failed to load Florence-2 model: %s", exc, exc_info=True)
        sys.exit(1)
    yield


app = FastAPI(title="Florence2_Service", lifespan=lifespan)


@app.post("/infer", response_model=Florence2Response, responses={400: {"model": ErrorResponse}})
async def infer(request: Florence2Request):
    """Run Florence-2 phrase grounding inference on the provided image."""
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
    result = predict_florence2(
        model=app.state.model,
        processor=app.state.processor,
        image=image,
        object_name=request.object_name,
    )

    return Florence2Response(
        count=result["count"],
        bboxes=result["bboxes"],
        labels=result["labels"],
    )


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8002)
