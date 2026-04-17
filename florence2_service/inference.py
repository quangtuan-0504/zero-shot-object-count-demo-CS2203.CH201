"""Florence-2 inference logic.

References: florence2_inference.ipynb
"""

import logging

import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

logger = logging.getLogger(__name__)

TASK_PROMPT = "<CAPTION_TO_PHRASE_GROUNDING>"


def load_florence2_model(
    model_id: str = "microsoft/Florence-2-large",
) -> tuple[AutoModelForCausalLM, AutoProcessor]:
    """Load Florence-2 model and processor from HuggingFace.

    Returns:
        ``(model, processor)`` ready for inference on CUDA.
    """
    logger.info("Loading Florence-2 model: %s …", model_id)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=True,
            torch_dtype="auto",
        )
        .eval()
        .cuda()
    )
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    logger.info("Florence-2 model loaded on CUDA.")
    return model, processor


def predict_florence2(
    model: AutoModelForCausalLM,
    processor: AutoProcessor,
    image: Image.Image,
    object_name: str,
) -> dict:
    """Run CAPTION_TO_PHRASE_GROUNDING inference.

    Args:
        model:       Loaded Florence-2 model.
        processor:   Corresponding processor.
        image:       PIL RGB image.
        object_name: Object name to ground (e.g. ``"birds"``).

    Returns:
        ``{"count": int, "bboxes": [[x1,y1,x2,y2], ...], "labels": [...]}``
    """
    image = image.convert("RGB")
    prompt = TASK_PROMPT + object_name

    inputs = processor(text=prompt, images=image, return_tensors="pt").to(
        "cuda", torch.float16
    )

    with torch.no_grad():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"].cuda(),
            pixel_values=inputs["pixel_values"].cuda(),
            max_new_tokens=512,
            early_stopping=False,
            do_sample=False,
            num_beams=3,
        )

    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    parsed = processor.post_process_generation(
        generated_text,
        task=TASK_PROMPT,
        image_size=(image.width, image.height),
    )

    result = parsed[TASK_PROMPT]
    bboxes = result.get("bboxes", [])
    labels = result.get("labels", [])

    return {
        "count": len(bboxes),
        "bboxes": bboxes,
        "labels": labels,
    }
