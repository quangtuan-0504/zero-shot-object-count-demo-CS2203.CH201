"""CLIP-Count inference logic.

References: clipcount_inference.ipynb
"""

import base64
import io
import logging
import os
import subprocess
import sys

import cv2
import gdown
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths (relative to clipcount_service/)
# ---------------------------------------------------------------------------
_SERVICE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.join(_SERVICE_DIR, "CLIP-Count")
CKPT_PATH = os.path.join(_SERVICE_DIR, "clipcount_pretrained.ckpt")
GDRIVE_FILE_ID = "17Dj0tjd29lPGOGYEF5IrE8aPClXUjTrR"


# ---------------------------------------------------------------------------
# Setup helpers
# ---------------------------------------------------------------------------

def clone_repo_if_needed() -> None:
    """Clone the CLIP-Count repo if it doesn't already exist and add to sys.path."""
    if not os.path.exists(REPO_DIR):
        logger.info("Cloning CLIP-Count repo …")
        subprocess.check_call(
            ["git", "clone", "-q", "https://github.com/songrise/CLIP-Count.git", REPO_DIR]
        )
        logger.info("Clone complete.")
    else:
        logger.info("CLIP-Count repo already exists.")

    if REPO_DIR not in sys.path:
        sys.path.insert(0, REPO_DIR)


def download_weights_if_needed() -> None:
    """Download the pretrained checkpoint from Google Drive if missing."""
    if not os.path.exists(CKPT_PATH):
        logger.info("Downloading CLIP-Count checkpoint …")
        gdown.download(id=GDRIVE_FILE_ID, output=CKPT_PATH, quiet=False)
        logger.info("Download complete.")
    else:
        logger.info("Checkpoint already exists.")


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_clipcount_model(
    ckpt_path: str = CKPT_PATH,
    device: torch.device | None = None,
):
    """Initialise CLIPCount with fixed config and load pretrained weights.

    The Lightning checkpoint wraps weights with a ``model.`` prefix which is
    stripped before loading (``strict=False`` because frozen CLIP weights are
    not saved in the checkpoint).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Import after repo is on sys.path
    from models.clip_count import CLIPCount  # type: ignore

    model = CLIPCount(
        fim_depth=4,
        fim_num_heads=8,
        use_coop=True,
        use_vpt=True,
        coop_width=2,
        vpt_width=20,
        vpt_depth=10,
        backbone="b16",
        use_fim=False,
        use_mixed_fim=True,
        unfreeze_vit=False,
    )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = {
        k.replace("model.", "", 1): v
        for k, v in ckpt["state_dict"].items()
        if k.startswith("model.")
    }
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    model.to(device)
    logger.info("CLIPCount model loaded on %s", device)
    return model


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def predict_clipcount(
    model,
    image: Image.Image,
    prompt: str,
    stride: int = 128,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Run sliding-window density-map inference.

    Args:
        model:  Loaded CLIPCount model.
        image:  PIL RGB image.
        prompt: Object name to count (e.g. ``"birds"``).
        stride: Sliding window stride (default 128).

    Returns:
        ``(predicted_count, heatmap_overlay, raw_density_map)``
        where *heatmap_overlay* is an HxWx3 float array and
        *raw_density_map* is an HxW float array.
    """
    import util.misc as misc  # type: ignore
    from util.constant import SCALE_FACTOR  # type: ignore

    device = next(model.parameters()).device

    img = TF.to_tensor(image.convert("RGB")).unsqueeze(0).to(device)
    img = TF.resize(img, 384)

    raw_h, raw_w = img.shape[2], img.shape[3]

    with torch.no_grad():
        with torch.cuda.amp.autocast():
            patches, _ = misc.sliding_window(img, stride=stride)
            patches = torch.from_numpy(patches).float().to(device)

            prompts = np.repeat([prompt], patches.shape[0], axis=0)

            output = model(patches, prompts)
            output = output.unsqueeze(1)
            output = misc.window_composite(output, stride=stride)
            output = output.squeeze(1)
            output = output[:, :, :raw_w]

    pred_cnt = torch.sum(output[0] / SCALE_FACTOR).item()

    density_map = output[0].detach().cpu().numpy()
    density_norm = density_map / (density_map.max() + 1e-8)
    density_color = (
        cv2.applyColorMap(np.uint8(255 * (1.0 - density_norm)), cv2.COLORMAP_JET)
        / 255.0
    )

    img_np = img.squeeze(0).permute(1, 2, 0).cpu().numpy()
    heatmap = 0.33 * img_np + 0.67 * density_color
    heatmap = heatmap / (heatmap.max() + 1e-8)

    return pred_cnt, heatmap, density_map


# ---------------------------------------------------------------------------
# Encoding helper
# ---------------------------------------------------------------------------

def encode_array_to_b64(array: np.ndarray) -> str:
    """Convert a numpy array (float or uint8) to a PNG base64 string.

    For float arrays the values are normalised to 0-255 before encoding.
    """
    if array.dtype != np.uint8:
        arr = array.copy()
        arr = arr - arr.min()
        mx = arr.max()
        if mx > 0:
            arr = arr / mx
        arr = (arr * 255).astype(np.uint8)
    else:
        arr = array

    # Handle HxW (grayscale) and HxWx3 (colour)
    img = Image.fromarray(arr if arr.ndim == 2 else cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")
