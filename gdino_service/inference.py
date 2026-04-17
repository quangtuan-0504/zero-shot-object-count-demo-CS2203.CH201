"""Grounding DINO (± Contrastive CLIP Re-ranking) inference logic.

References: inference_gdino_clip.ipynb
"""

import logging
import os
import time
import urllib.request

import clip
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.ops as ops
from PIL import Image

import groundingdino
import groundingdino.datasets.transforms as T
from groundingdino.util import box_ops
from groundingdino.util.inference import load_model as _load_gdino_model
from groundingdino.util.inference import predict

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_SERVICE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(_SERVICE_DIR, "weights")
WEIGHTS_PATH = os.path.join(WEIGHTS_DIR, "groundingdino_swint_ogc.pth")
WEIGHTS_URL = (
    "https://github.com/IDEA-Research/GroundingDINO/releases/download/"
    "v0.1.0-alpha/groundingdino_swint_ogc.pth"
)

GD_ROOT = os.path.dirname(groundingdino.__file__)
GDINO_CONFIG = os.path.join(GD_ROOT, "config", "GroundingDINO_SwinT_OGC.py")


# ---------------------------------------------------------------------------
# Image transform for GroundingDINO
# ---------------------------------------------------------------------------
_transform = T.Compose([
    T.RandomResize([800], max_size=1333),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# ---------------------------------------------------------------------------
# Distractor map for CLIP contrastive filtering
# ---------------------------------------------------------------------------
DISTRACTOR_MAP: dict[str, list[str]] = {
    "bird":       ["butterfly", "dragonfly", "moth"],
    "butterfly":  ["bird", "moth", "dragonfly"],
    "dragonfly":  ["butterfly", "bird"],
    "bee":        ["wasp", "fly"],
    "ant":        ["spider", "beetle"],
    "dog":        ["cat", "fox"],
    "cat":        ["dog", "rabbit"],
    "people":     ["mannequin", "statue", "doll"],
    "person":     ["mannequin", "statue", "doll"],
    "duck":       ["goose", "swan"],
    "goose":      ["duck", "swan"],
    "geese":      ["duck", "swan"],
    "swan":       ["duck", "goose"],
    "pigeon":     ["dove", "sparrow"],
    "crow":       ["raven", "pigeon"],
    "apple":      ["orange", "tomato"],
    "orange":     ["apple", "lemon"],
    "tomato":     ["apple", "cherry"],
    "strawberry": ["tomato", "cherry"],
}


# ---------------------------------------------------------------------------
# Weight download
# ---------------------------------------------------------------------------

def download_gdino_weights(weights_path: str = WEIGHTS_PATH) -> None:
    """Download GroundingDINO SwinT weights from GitHub releases if missing."""
    if os.path.isfile(weights_path):
        logger.info("GroundingDINO weights already exist at %s", weights_path)
        return

    os.makedirs(os.path.dirname(weights_path), exist_ok=True)
    logger.info("Downloading GroundingDINO weights to %s …", weights_path)
    urllib.request.urlretrieve(WEIGHTS_URL, weights_path)
    size_mb = os.path.getsize(weights_path) / 1e6
    logger.info("Download complete (%.0f MB).", size_mb)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_gdino_model(
    config_path: str = GDINO_CONFIG,
    weights_path: str = WEIGHTS_PATH,
    device: str | None = None,
):
    """Load GroundingDINO SwinT model."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info("Loading GroundingDINO …")
    model = _load_gdino_model(config_path, weights_path, device=device)
    model.eval()
    params = sum(p.numel() for p in model.parameters()) / 1e6
    logger.info("GroundingDINO loaded on %s (%.1fM params)", device, params)
    return model


def load_clip_model(
    model_name: str = "ViT-B/32",
    device: str | None = None,
):
    """Load CLIP model and preprocess function."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info("Loading CLIP [%s] …", model_name)
    clip_model, clip_preprocess = clip.load(model_name, device=device)
    clip_model.eval()
    params = sum(p.numel() for p in clip_model.parameters()) / 1e6
    logger.info("CLIP loaded on %s (%.1fM params)", device, params)
    return clip_model, clip_preprocess



# ---------------------------------------------------------------------------
# Distractor lookup
# ---------------------------------------------------------------------------

def get_distractors(category: str, top_k: int = 3) -> list[str]:
    """Look up distractors for a category, with fuzzy matching support."""
    cat = category.lower().strip()
    if cat in DISTRACTOR_MAP:
        return DISTRACTOR_MAP[cat][:top_k]
    # Fuzzy: substring match
    for key, distractors in DISTRACTOR_MAP.items():
        if key in cat or cat in key:
            return distractors[:top_k]
    return []


# ---------------------------------------------------------------------------
# CLIP contrastive verification
# ---------------------------------------------------------------------------

@torch.no_grad()
def clip_verify_boxes(
    clip_model,
    clip_preprocess,
    image: Image.Image,
    boxes_xyxy: torch.Tensor,
    query_text: str,
    distractors: list[str],
    margin: float = 0.01,
    min_sim: float = 0.15,
) -> torch.Tensor:
    """Filter boxes using Contrastive CLIP scoring.

    Returns:
        Boolean keep_mask of shape ``[N]``.
    """
    if boxes_xyxy.shape[0] == 0:
        return torch.zeros(0, dtype=torch.bool)

    W, H = image.size
    device = next(clip_model.parameters()).device

    # Build text prompts
    all_texts = [f"a photo of {query_text}"]
    if distractors:
        all_texts += [f"a photo of {d}" for d in distractors]

    text_tokens = clip.tokenize(all_texts).to(device)
    text_features = clip_model.encode_text(text_tokens)
    text_features = F.normalize(text_features, dim=-1)

    # Crop each box from the image
    crops = []
    for box in boxes_xyxy:
        x1, y1, x2, y2 = box.tolist()
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(W, int(x2)), min(H, int(y2))
        if x2 > x1 and y2 > y1:
            crop = image.crop((x1, y1, x2, y2))
        else:
            crop = image.resize((224, 224))
        crops.append(clip_preprocess(crop))

    crop_batch = torch.stack(crops).to(device)
    img_features = clip_model.encode_image(crop_batch)
    img_features = F.normalize(img_features, dim=-1)

    sim_matrix = img_features @ text_features.T  # [N, num_texts]
    query_sim = sim_matrix[:, 0]

    keep_mask = query_sim >= min_sim

    if distractors and sim_matrix.shape[1] > 1:
        distractor_sim = sim_matrix[:, 1:].max(dim=1).values
        keep_mask = keep_mask & (query_sim > distractor_sim + margin)

    return keep_mask


# ---------------------------------------------------------------------------
# Main counting function
# ---------------------------------------------------------------------------

@torch.no_grad()
def count_image(
    gdino_model,
    clip_model,
    clip_preprocess,
    image: Image.Image,
    query: str,
    use_clip: bool,
    config: dict | None = None,
) -> dict:
    """Detection + NMS + optional CLIP reranking.

    Args:
        gdino_model:    Loaded GroundingDINO model.
        clip_model:     Loaded CLIP model.
        clip_preprocess: CLIP preprocess function.
        image:          PIL RGB image.
        query:          Object category text (e.g. ``"birds"``).
        use_clip:       ``True`` for GDINO+CLIP, ``False`` for GDINO only.
        config:         Optional overrides for thresholds.

    Returns:
        Dict with ``count``, ``bboxes``, ``scores``, ``time_ms``, ``clip_removed``.
    """
    cfg = {
        "box_threshold": 0.23,
        "text_threshold": 0.20,
        "nms_iou": 0.50,
        "clip_margin": 0.01,
        "clip_top_k": 2,
        "clip_min_sim": 0.15,
    }
    if config:
        cfg.update(config)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()

    W, H = image.size

    # Transform image for GroundingDINO
    img_tensor, _ = _transform(image, None)

    # Prompt formatting
    prompt = query.strip().rstrip(".") + "."

    # GroundingDINO detection
    boxes_cxcywh, scores, _phrases = predict(
        model=gdino_model,
        image=img_tensor,
        caption=prompt,
        box_threshold=cfg["box_threshold"],
        text_threshold=cfg["text_threshold"],
        device=device,
    )

    if boxes_cxcywh.shape[0] == 0:
        return {
            "count": 0,
            "bboxes": [],
            "scores": [],
            "time_ms": (time.perf_counter() - t0) * 1000,
            "clip_removed": 0,
        }

    # Convert to pixel xyxy
    boxes_xyxy = box_ops.box_cxcywh_to_xyxy(boxes_cxcywh) * torch.tensor(
        [W, H, W, H], dtype=torch.float32
    )

    # NMS
    keep_nms = ops.nms(boxes_xyxy, scores, iou_threshold=cfg["nms_iou"])
    boxes_xyxy = boxes_xyxy[keep_nms]
    scores = scores[keep_nms]

    n_before_clip = len(boxes_xyxy)

    # Contrastive CLIP Re-ranking (optional)
    if use_clip and len(boxes_xyxy) > 0:
        query_text = query.replace("_", " ").strip().lower()
        distractors = get_distractors(query, top_k=cfg.get("clip_top_k", 2))
        keep_clip = clip_verify_boxes(
            clip_model=clip_model,
            clip_preprocess=clip_preprocess,
            image=image,
            boxes_xyxy=boxes_xyxy,
            query_text=query_text,
            distractors=distractors,
            margin=cfg.get("clip_margin", 0.01),
            min_sim=cfg.get("clip_min_sim", 0.15),
        ).to(boxes_xyxy.device)
        boxes_xyxy = boxes_xyxy[keep_clip]
        scores = scores[keep_clip]

    elapsed_ms = (time.perf_counter() - t0) * 1000

    return {
        "count": len(boxes_xyxy),
        "bboxes": boxes_xyxy.cpu().tolist(),
        "scores": scores.cpu().tolist(),
        "time_ms": elapsed_ms,
        "clip_removed": n_before_clip - len(boxes_xyxy),
    }
