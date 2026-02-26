"""Core segmentation using SAM2 or SAM with automatic mask generation."""

import logging
import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

logger = logging.getLogger(__name__)

# Model registry: name -> (module_path, checkpoint_url, model_type)
SAM2_MODELS = {
    "sam2_hiera_tiny": (
        "sam2",
        "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_tiny.pt",
        "sam2_hiera_t",
    ),
    "sam2_hiera_small": (
        "sam2",
        "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_small.pt",
        "sam2_hiera_s",
    ),
    "sam2_hiera_base": (
        "sam2",
        "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_base_plus.pt",
        "sam2_hiera_b+",
    ),
}

SAM1_MODELS = {
    "sam_vit_b": (
        "segment_anything",
        "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
        "vit_b",
    ),
    "sam_vit_l": (
        "segment_anything",
        "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth",
        "vit_l",
    ),
    "sam_vit_h": (
        "segment_anything",
        "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
        "vit_h",
    ),
}

ALL_MODELS = {**SAM2_MODELS, **SAM1_MODELS}


def get_device(requested: str = "cpu") -> torch.device:
    """Resolve compute device."""
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if requested == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _download_checkpoint(url: str, model_name: str) -> str:
    """Download model checkpoint if not cached."""
    cache_dir = Path.home() / ".cache" / "sat-sam"
    cache_dir.mkdir(parents=True, exist_ok=True)
    filename = url.split("/")[-1]
    filepath = cache_dir / filename
    if filepath.exists():
        logger.info("Using cached checkpoint: %s", filepath)
        return str(filepath)
    logger.info("Downloading %s checkpoint from %s ...", model_name, url)
    import urllib.request
    urllib.request.urlretrieve(url, str(filepath))
    logger.info("Saved to %s", filepath)
    return str(filepath)


def _load_sam2(model_name: str, device: torch.device):
    """Load SAM2 model and return auto mask generator."""
    _, url, model_cfg = SAM2_MODELS[model_name]
    checkpoint = _download_checkpoint(url, model_name)
    try:
        from sam2.build_sam import build_sam2
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

        sam = build_sam2(model_cfg, checkpoint, device=device)
        return SAM2AutomaticMaskGenerator, sam
    except ImportError:
        logger.warning("sam2 package not found, trying alternative import...")
        raise ImportError(
            "Could not import sam2. Install with: pip install segment-anything-2"
        )


def _load_sam1(model_name: str, device: torch.device):
    """Load original SAM model and return auto mask generator."""
    _, url, model_type = SAM1_MODELS[model_name]
    checkpoint = _download_checkpoint(url, model_name)
    try:
        from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

        sam = sam_model_registry[model_type](checkpoint=checkpoint)
        sam.to(device=device)
        return SamAutomaticMaskGenerator, sam
    except ImportError:
        raise ImportError(
            "Could not import segment_anything. Install with: pip install segment-anything"
        )


def load_image(image_path: str) -> np.ndarray:
    """Load image as RGB numpy array."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")
    # Convert BGR to RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # If grayscale (all channels same), keep as 3-channel for SAM
    return img_rgb


def run_segmentation(
    image_path: str,
    model_name: str = "sam2_hiera_tiny",
    device_str: str = "cpu",
    points_per_side: int = 32,
    pred_iou_thresh: float = 0.7,
    stability_score_thresh: float = 0.8,
    min_mask_region_area: int = 100,
) -> tuple:
    """
    Run automatic mask generation on a satellite image.

    Returns:
        (masks, image) where masks is a list of dicts with keys:
            segmentation, area, bbox, predicted_iou, stability_score
        and image is the loaded RGB numpy array.
    """
    device = get_device(device_str)
    logger.info("Using device: %s", device)
    logger.info("Loading model: %s", model_name)

    image = load_image(image_path)

    # Load appropriate model
    if model_name in SAM2_MODELS:
        GeneratorClass, sam = _load_sam2(model_name, device)
    elif model_name in SAM1_MODELS:
        GeneratorClass, sam = _load_sam1(model_name, device)
    else:
        raise ValueError(
            f"Unknown model: {model_name}. Available: {list(ALL_MODELS.keys())}"
        )

    # Configure mask generator with satellite-optimized params
    generator = GeneratorClass(
        model=sam,
        points_per_side=points_per_side,
        pred_iou_thresh=pred_iou_thresh,
        stability_score_thresh=stability_score_thresh,
        min_mask_region_area=min_mask_region_area,
    )

    logger.info(
        "Running auto-segmentation (points_per_side=%d, min_area=%d)...",
        points_per_side,
        min_mask_region_area,
    )
    masks = generator.generate(image)
    logger.info("Generated %d segments", len(masks))

    # Sort by area descending
    masks = sorted(masks, key=lambda x: x["area"], reverse=True)

    return masks, image
