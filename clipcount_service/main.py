"""ClipCount_Service — FastAPI app for CLIP-Count inference.

Runs on port 8001.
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
from shared.schemas import ClipCountRequest, ClipCountResponse, ErrorResponse  # noqa: E402

from inference import (  # noqa: E402
    clone_repo_if_needed,
    download_weights_if_needed,
    encode_array_to_b64,
    load_clipcount_model,
    predict_clipcount,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: clone repo, download weights, load model."""
    try:
        clone_repo_if_needed()
        download_weights_if_needed()
        app.state.model = load_clipcount_model()
    except Exception as exc:
        logger.error("Failed to load CLIP-Count model: %s", exc, exc_info=True)
        sys.exit(1)
    yield


app = FastAPI(title="ClipCount_Service", lifespan=lifespan)


@app.post("/infer", response_model=ClipCountResponse, responses={400: {"model": ErrorResponse}})
async def infer(request: ClipCountRequest):
    """Run CLIP-Count inference on the provided image."""
    # Decode base64 → PIL Image
    try:
        image_bytes = base64.b64decode(request.image_b64)
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Không thể đọc ảnh từ base64. Vui lòng gửi ảnh JPEG/PNG hợp lệ.")

    # Inference
    pred_cnt, heatmap, density_map = predict_clipcount(
        model=app.state.model,
        image=image,
        prompt=request.object_name,
    )

    return ClipCountResponse(
        count=pred_cnt,
        heatmap_b64=encode_array_to_b64(heatmap),
        density_map_b64=encode_array_to_b64(density_map),
    )


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8001)
