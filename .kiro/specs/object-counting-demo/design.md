# Tài liệu Thiết kế — Hệ thống Demo Đếm Đối tượng

## Tổng quan

Hệ thống demo đếm đối tượng trong ảnh sử dụng kiến trúc microservices gồm 5 thành phần:
- **Frontend** (Streamlit): Giao diện người dùng cho upload ảnh, chọn phương pháp, hiển thị kết quả
- **Backend Gateway** (FastAPI): Điểm trung tâm nhận request từ Frontend, định tuyến đến Child Backend phù hợp
- **ClipCount_Service** (FastAPI): Inference CLIP-Count density map
- **Florence2_Service** (FastAPI): Inference Florence-2 phrase grounding
- **GDino_Service** (FastAPI): Inference Grounding DINO và GDINO+CLIP detection

Mỗi Child Backend chạy trong virtual environment riêng biệt để tránh xung đột thư viện. Giao tiếp giữa các service qua HTTP/REST với dữ liệu ảnh được truyền dưới dạng base64.

### Quyết định thiết kế chính

1. **Base64 encoding cho ảnh**: Ảnh được encode base64 trong JSON body thay vì multipart form-data, đơn giản hóa việc chuyển tiếp qua Gateway.
2. **Gateway pattern**: Backend Gateway đóng vai trò reverse proxy đơn giản, không xử lý logic inference, chỉ định tuyến và xử lý timeout/lỗi.
3. **Model loading tại startup**: Tất cả model weights được tải và nạp vào memory khi service khởi động (lifespan event), đảm bảo inference nhanh.
4. **Tách biệt virtual environment**: 3 Child Backend dùng 3 venv riêng do xung đột phiên bản thư viện (transformers 4.41.2 vs 4.35.2, torch versions khác nhau).

## Kiến trúc

### High-Level Architecture

```mermaid
graph TB
    User[Người dùng]
    FE[Frontend<br/>Streamlit :8501]
    GW[Backend Gateway<br/>FastAPI :8000]
    CC[ClipCount_Service<br/>FastAPI :8001]
    FL[Florence2_Service<br/>FastAPI :8002]
    GD[GDino_Service<br/>FastAPI :8003]

    User -->|Browser| FE
    FE -->|HTTP POST /predict| GW
    GW -->|method=clipcount| CC
    GW -->|method=florence2| FL
    GW -->|method=gdino / gdino_clip| GD
```

### Luồng dữ liệu (Data Flow)

```mermaid
sequenceDiagram
    participant U as Người dùng
    participant FE as Frontend
    participant GW as Gateway
    participant CS as Child Service

    U->>FE: Upload ảnh + chọn method + nhập object name
    FE->>FE: Validate input, encode ảnh base64
    FE->>GW: POST /predict {image_b64, method, object_name}
    GW->>GW: Validate request, xác định target service
    GW->>CS: POST /infer {image_b64, object_name, ...params}
    CS->>CS: Decode ảnh, chạy inference
    CS-->>GW: {count, visualizations, metadata}
    GW-->>FE: Forward response
    FE->>FE: Decode kết quả, render UI
    FE-->>U: Hiển thị kết quả
```

### Cấu trúc thư mục dự án

```
project/
├── frontend/
│   └── app.py                    # Streamlit app
├── backend_gateway/
│   ├── main.py                   # FastAPI gateway
│   ├── config.py                 # Service URLs, timeout config
│   └── requirements.txt
├── clipcount_service/
│   ├── main.py                   # FastAPI service
│   ├── inference.py              # CLIP-Count inference logic
│   └── requirements.txt          # requirements_clipcount.txt
├── florence2_service/
│   ├── main.py                   # FastAPI service
│   ├── inference.py              # Florence-2 inference logic
│   └── requirements.txt          # requirements_florence2.txt
├── gdino_service/
│   ├── main.py                   # FastAPI service
│   ├── inference.py              # GDINO + CLIP inference logic
│   └── requirements.txt          # requirements_gdinoclip.txt
└── shared/
    └── schemas.py                # Pydantic models dùng chung
```

## Thành phần và Giao diện (Components & Interfaces)

### 1. Frontend (Streamlit)

**Trách nhiệm**: Giao diện người dùng, validate input, gửi request, hiển thị kết quả.

**Giao diện chính**:
- Sidebar: Upload ảnh (file hoặc URL), chọn phương pháp (radio buttons), nhập tên đối tượng, nút Predict
- Main area: Hiển thị ảnh gốc và kết quả (density map hoặc bounding boxes tùy phương pháp)

**Hàm chính**:
```python
def validate_image(uploaded_file: UploadedFile | None, url: str | None) -> tuple[Image.Image, bytes]:
    """Validate và trả về PIL Image + raw bytes. Raise ValueError nếu invalid."""

def encode_image_b64(image_bytes: bytes) -> str:
    """Encode raw image bytes sang base64 string."""

def send_predict_request(image_b64: str, method: str, object_name: str) -> dict:
    """Gửi POST request đến Gateway, trả về response dict. Raise trên lỗi HTTP."""

def render_clipcount_result(original_image: Image.Image, result: dict) -> None:
    """Hiển thị kết quả CLIP-Count: count, heatmap overlay, raw density map."""

def render_bbox_result(original_image: Image.Image, result: dict, method: str) -> None:
    """Hiển thị kết quả bbox-based: count, ảnh với bounding boxes, metadata."""
```

### 2. Backend Gateway (FastAPI)

**Trách nhiệm**: Nhận request từ Frontend, validate, định tuyến đến Child Backend, xử lý timeout/lỗi.

**API Endpoints**:

#### `POST /predict`

Request body:
```json
{
  "image_b64": "base64_encoded_image_string",
  "method": "clipcount | florence2 | gdino | gdino_clip",
  "object_name": "birds"
}
```

Response: Forward trực tiếp response từ Child Backend.

**Routing logic**:
```python
SERVICE_MAP = {
    "clipcount": "http://localhost:8001/infer",
    "florence2": "http://localhost:8002/infer",
    "gdino": "http://localhost:8003/infer",
    "gdino_clip": "http://localhost:8003/infer",
}

async def route_request(request: PredictRequest) -> dict:
    """Xác định target URL, forward request, xử lý timeout/lỗi."""
```

**Xử lý lỗi**:
- Child Backend không khả dụng → HTTP 503
- Timeout → HTTP 504
- Child Backend trả lỗi → Forward mã lỗi và message

### 3. ClipCount_Service (FastAPI)

**Trách nhiệm**: Inference CLIP-Count, trả về predicted count + density map visualizations.

#### `POST /infer`

Request body:
```json
{
  "image_b64": "base64_encoded_image_string",
  "object_name": "birds"
}
```

Response:
```json
{
  "count": 42.5,
  "heatmap_b64": "base64_encoded_heatmap_image",
  "density_map_b64": "base64_encoded_density_map_image"
}
```

**Hàm inference** (dựa trên `clipcount_inference.ipynb`):
```python
def load_clipcount_model(ckpt_path: str, device: torch.device) -> CLIPCount:
    """Load CLIPCount model với config cố định: fim_depth=4, fim_num_heads=8, 
    use_coop=True, use_vpt=True, coop_width=2, vpt_width=20, vpt_depth=10, 
    backbone='b16', use_fim=False, use_mixed_fim=True."""

def predict_clipcount(model: CLIPCount, image: Image.Image, prompt: str, stride: int = 128) -> tuple[float, np.ndarray, np.ndarray]:
    """Resize ảnh về 384px, sliding window inference, trả về (count, heatmap, density_map)."""

def encode_array_to_b64(array: np.ndarray) -> str:
    """Convert numpy array (heatmap/density) sang PNG base64 string."""
```

### 4. Florence2_Service (FastAPI)

**Trách nhiệm**: Inference Florence-2 phrase grounding, trả về bounding boxes + count.

#### `POST /infer`

Request body:
```json
{
  "image_b64": "base64_encoded_image_string",
  "object_name": "birds"
}
```

Response:
```json
{
  "count": 5,
  "bboxes": [[x1, y1, x2, y2], ...],
  "labels": ["birds", "birds", ...]
}
```

**Hàm inference** (dựa trên `florence2_inference.ipynb`):
```python
def load_florence2_model(model_id: str = "microsoft/Florence-2-large") -> tuple[AutoModelForCausalLM, AutoProcessor]:
    """Load Florence-2 model và processor từ HuggingFace."""

def predict_florence2(model, processor, image: Image.Image, object_name: str) -> dict:
    """Chạy CAPTION_TO_PHRASE_GROUNDING task. Config: max_new_tokens=512, 
    early_stopping=False, do_sample=False, num_beams=3."""
```

### 5. GDino_Service (FastAPI)

**Trách nhiệm**: Inference Grounding DINO (± CLIP reranking), trả về bounding boxes + count + metadata.

#### `POST /infer`

Request body:
```json
{
  "image_b64": "base64_encoded_image_string",
  "object_name": "birds",
  "use_clip": true
}
```

Response:
```json
{
  "count": 8,
  "bboxes": [[x1, y1, x2, y2], ...],
  "scores": [0.85, 0.72, ...],
  "time_ms": 234.5,
  "clip_removed": 2
}
```

**Hàm inference** (dựa trên `inference_gdino_clip.ipynb`):
```python
def load_gdino_model(config_path: str, weights_path: str, device: str) -> Model:
    """Load GroundingDINO SwinT model."""

def load_clip_model(model_name: str = "ViT-B/32", device: str = "cuda") -> tuple:
    """Load CLIP model và preprocess function."""

def count_image(gdino_model, clip_model, clip_preprocess, image: Image.Image, 
                query: str, use_clip: bool, config: dict) -> dict:
    """Detection + NMS + optional CLIP reranking.
    Config mặc định: box_threshold=0.23, text_threshold=0.20, nms_iou=0.50,
    clip_margin=0.01, clip_top_k=2, clip_min_sim=0.15."""

def get_distractors(category: str, top_k: int = 3) -> list[str]:
    """Tra cứu distractor map cho CLIP contrastive scoring."""

def clip_verify_boxes(clip_model, clip_preprocess, image: Image.Image, 
                      boxes_xyxy: torch.Tensor, query_text: str, 
                      distractors: list[str], margin: float, min_sim: float) -> torch.Tensor:
    """Contrastive CLIP scoring, trả về boolean keep_mask."""
```

### 6. Startup / Lifespan Logic (mỗi Child Backend)

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: download weights nếu chưa có, load model vào memory
    try:
        download_weights_if_needed()
        app.state.model = load_model()
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        sys.exit(1)
    yield
    # Shutdown: cleanup
```

## Mô hình Dữ liệu (Data Models)

### Pydantic Schemas

```python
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
```

### Service Configuration

```python
# backend_gateway/config.py
class GatewayConfig:
    CLIPCOUNT_URL: str = "http://localhost:8001/infer"
    FLORENCE2_URL: str = "http://localhost:8002/infer"
    GDINO_URL: str = "http://localhost:8003/infer"
    REQUEST_TIMEOUT: float = 120.0  # seconds - inference có thể lâu với model lớn

SERVICE_MAP = {
    "clipcount": GatewayConfig.CLIPCOUNT_URL,
    "florence2": GatewayConfig.FLORENCE2_URL,
    "gdino": GatewayConfig.GDINO_URL,
    "gdino_clip": GatewayConfig.GDINO_URL,
}
```

