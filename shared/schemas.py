from pydantic import BaseModel, Field
from typing import Literal


# --- Gateway ---
class PredictRequest(BaseModel):
    image_b64: str = Field(..., description="Base64 encoded image (JPEG/PNG)")
    method: Literal["clipcount", "florence2", "gdino", "gdino_clip"]
    object_name: str = Field(..., min_length=1, description="Tên đối tượng cần đếm")


# --- ClipCount Service ---
class ClipCountRequest(BaseModel):
    image_b64: str
    object_name: str = Field(..., min_length=1)


class ClipCountResponse(BaseModel):
    count: float = Field(..., description="Predicted count (float do density map)")
    heatmap_b64: str = Field(..., description="Density heatmap overlay, PNG base64")
    density_map_b64: str = Field(..., description="Raw density map, PNG base64")


# --- Florence2 Service ---
class Florence2Request(BaseModel):
    image_b64: str
    object_name: str = Field(..., min_length=1)


class Florence2Response(BaseModel):
    count: int = Field(..., description="Số bounding box phát hiện")
    bboxes: list[list[float]] = Field(..., description="List of [x1, y1, x2, y2]")
    labels: list[str] = Field(..., description="Label cho mỗi bbox")


# --- GDino Service ---
class GDinoRequest(BaseModel):
    image_b64: str
    object_name: str = Field(..., min_length=1)
    use_clip: bool = Field(False, description="True = GDINO+CLIP, False = GDINO only")


class GDinoResponse(BaseModel):
    count: int = Field(..., description="Số đối tượng sau NMS (và CLIP nếu bật)")
    bboxes: list[list[float]] = Field(..., description="List of [x1, y1, x2, y2] pixel coords")
    scores: list[float] = Field(..., description="Confidence score cho mỗi bbox")
    time_ms: float = Field(..., description="Thời gian xử lý (ms)")
    clip_removed: int = Field(0, description="Số box bị CLIP loại bỏ (0 nếu không dùng CLIP)")


# --- Error Response ---
class ErrorResponse(BaseModel):
    detail: str = Field(..., description="Mô tả lỗi")
