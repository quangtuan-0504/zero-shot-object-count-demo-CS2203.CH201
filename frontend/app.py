import base64
import io
from typing import Optional

import requests
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

GATEWAY_URL = "http://0.0.0.0:8000/predict"
REQUEST_TIMEOUT = 130  # slightly above gateway's 120s timeout

METHOD_MAP = {
    "CLIP-Count": "clipcount",
    "Florence-2": "florence2",
    "Grounding DINO": "gdino",
    "Grounding DINO + CLIP": "gdino_clip",
}


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def validate_image(
    uploaded_file: Optional[st.runtime.uploaded_file_manager.UploadedFile],
    url: str,
) -> tuple[Image.Image, bytes]:
    """Return (PIL Image, raw bytes) from upload or URL. Raises ValueError."""
    if uploaded_file is not None:
        raw = uploaded_file.getvalue()
        try:
            img = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception:
            raise ValueError("File tải lên không phải ảnh hợp lệ. Vui lòng dùng JPEG hoặc PNG.")
        return img, raw

    if url.strip():
        try:
            resp = requests.get(url.strip(), timeout=15)
            resp.raise_for_status()
            raw = resp.content
            img = Image.open(io.BytesIO(raw)).convert("RGB")
        except requests.RequestException:
            raise ValueError("Không thể tải ảnh từ URL. Vui lòng kiểm tra lại đường dẫn.")
        except Exception:
            raise ValueError("URL không trả về ảnh hợp lệ.")
        return img, raw

    raise ValueError("Chưa có ảnh. Vui lòng tải ảnh lên hoặc nhập URL.")


def encode_image_b64(image_bytes: bytes) -> str:
    """Encode raw image bytes to a base64 string."""
    return base64.b64encode(image_bytes).decode("utf-8")


def send_predict_request(image_b64: str, method: str, object_name: str) -> dict:
    """POST to Gateway and return the JSON response dict. Raises on HTTP error."""
    payload = {
        "image_b64": image_b64,
        "method": method,
        "object_name": object_name,
    }
    resp = requests.post(GATEWAY_URL, json=payload, timeout=REQUEST_TIMEOUT)
    data = resp.json()
    if resp.status_code >= 400:
        detail = data.get("detail", "Lỗi không xác định từ server.")
        raise RuntimeError(f"Server error ({resp.status_code}): {detail}")
    return data


# ---------------------------------------------------------------------------
# Result rendering
# ---------------------------------------------------------------------------

def _b64_to_image(b64_str: str) -> Image.Image:
    """Decode a base64 PNG string to a PIL Image."""
    return Image.open(io.BytesIO(base64.b64decode(b64_str)))


def _draw_bboxes(
    image: Image.Image,
    bboxes: list[list[float]],
    scores: list[float] | None = None,
    labels: list[str] | None = None,
) -> Image.Image:
    """Draw bounding boxes (and optional scores/labels) on a copy of the image."""
    img = image.copy()
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", size=14)
    except OSError:
        font = ImageFont.load_default()

    for i, box in enumerate(bboxes):
        x1, y1, x2, y2 = box
        draw.rectangle([x1, y1, x2, y2], outline="lime", width=2)
        parts: list[str] = []
        if labels and i < len(labels):
            parts.append(labels[i])
        if scores and i < len(scores):
            parts.append(f"{scores[i]:.2f}")
        if parts:
            text = " ".join(parts)
            draw.text((x1, max(y1 - 16, 0)), text, fill="lime", font=font)
    return img


def render_clipcount_result(original_image: Image.Image, result: dict) -> None:
    """Display CLIP-Count results: count, original, heatmap overlay, density map."""
    st.metric("Predicted Count", f"{result['count']:.2f}")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.image(original_image, caption="Ảnh gốc", use_container_width=True)
    with col2:
        heatmap = _b64_to_image(result["heatmap_b64"])
        st.image(heatmap, caption="Density Heatmap Overlay", use_container_width=True)
    with col3:
        density = _b64_to_image(result["density_map_b64"])
        st.image(density, caption="Raw Density Map", use_container_width=True)


def render_bbox_result(
    original_image: Image.Image, result: dict, method: str
) -> None:
    """Display bbox-based results with method-specific metadata."""
    st.metric("Predicted Count", result["count"])

    scores = result.get("scores")
    labels = result.get("labels")
    annotated = _draw_bboxes(original_image, result["bboxes"], scores, labels)

    col1, col2 = st.columns(2)
    with col1:
        st.image(original_image, caption="Ảnh gốc", use_container_width=True)
    with col2:
        st.image(annotated, caption="Kết quả phát hiện", use_container_width=True)

    # Method-specific metadata
    if method in ("gdino", "gdino_clip"):
        st.info(f"⏱ Thời gian xử lý: {result.get('time_ms', 0):.1f} ms")
    if method == "gdino_clip":
        st.info(f"🔍 Số box bị CLIP loại bỏ: {result.get('clip_removed', 0)}")


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title="Object Counting Demo", layout="wide")
    st.title("🔢 Object Counting Demo")

    # ---- Sidebar ----
    with st.sidebar:
        st.header("Cấu hình")

        uploaded_file = st.file_uploader(
            "Tải ảnh lên", type=["jpg", "jpeg", "png"], key="uploader"
        )
        image_url = st.text_input("Hoặc nhập URL ảnh", key="image_url")

        method_label = st.radio(
            "Phương pháp dự đoán",
            list(METHOD_MAP.keys()),
            key="method",
        )

        object_name = st.text_input(
            "Tên đối tượng cần đếm", placeholder="vd: birds, apples, people", key="obj_name"
        )

        predict_clicked = st.button("🚀 Predict", use_container_width=True)

    # ---- Validate & preview ----
    image: Image.Image | None = None
    image_bytes: bytes | None = None

    if uploaded_file or image_url.strip():
        try:
            image, image_bytes = validate_image(uploaded_file, image_url)
        except ValueError as exc:
            st.error(str(exc))

    # ---- Predict ----
    if predict_clicked:
        if image is None or image_bytes is None:
            st.warning("⚠️ Vui lòng tải ảnh lên hoặc nhập URL ảnh trước khi dự đoán.")
        elif not object_name.strip():
            st.warning("⚠️ Vui lòng nhập tên đối tượng cần đếm.")
        else:
            method_key = METHOD_MAP[method_label]
            b64 = encode_image_b64(image_bytes)
            with st.spinner("Đang xử lý... vui lòng chờ"):
                try:
                    result = send_predict_request(b64, method_key, object_name.strip())
                except RuntimeError as exc:
                    st.error(f"❌ {exc}")
                    result = None
                except requests.RequestException as exc:
                    st.error(f"❌ Không thể kết nối đến server: {exc}")
                    result = None

            if result is not None:
                st.success("✅ Hoàn tất!")
                if method_key == "clipcount":
                    render_clipcount_result(image, result)
                else:
                    render_bbox_result(image, result, method_key)


if __name__ == "__main__":
    main()
