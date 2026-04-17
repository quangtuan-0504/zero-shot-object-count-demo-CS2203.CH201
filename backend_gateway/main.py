import sys
import logging

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

sys.path.insert(0, "..")
from shared.schemas import PredictRequest, ErrorResponse
from config import SERVICE_MAP, GatewayConfig

logger = logging.getLogger("gateway")

app = FastAPI(title="Object Counting Gateway", version="1.0.0")


@app.post("/predict")
async def predict(request: PredictRequest):
    target_url = SERVICE_MAP.get(request.method)
    if target_url is None:
        raise HTTPException(status_code=400, detail=f"Unknown method: {request.method}")

    # Build request body for the child service
    body: dict = {
        "image_b64": request.image_b64,
        "object_name": request.object_name,
    }
    if request.method in ("gdino", "gdino_clip"):
        body["use_clip"] = request.method == "gdino_clip"

    try:
        async with httpx.AsyncClient(timeout=GatewayConfig.REQUEST_TIMEOUT) as client:
            response = await client.post(target_url, json=body)
    except httpx.ConnectError:
        raise HTTPException(status_code=503, detail="Child service unavailable")
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Child service timeout")

    # Forward child response (including errors)
    if response.status_code >= 400:
        return JSONResponse(status_code=response.status_code, content=response.json())

    return response.json()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
