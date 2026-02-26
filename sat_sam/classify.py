"""Classify segments using heuristic rules based on shape and intensity."""

import logging
from typing import Optional

import numpy as np
from skimage.measure import regionprops, label

logger = logging.getLogger(__name__)

# Classification categories
CATEGORIES = ["water", "building", "road", "vegetation", "ship", "open_land", "unknown"]

# Color map for visualization (RGB)
CATEGORY_COLORS = {
    "water": (30, 100, 255),       # Blue
    "building": (255, 50, 50),     # Red
    "road": (255, 230, 50),        # Yellow
    "vegetation": (50, 200, 50),   # Green
    "ship": (255, 150, 30),        # Orange
    "open_land": (180, 160, 120),  # Tan
    "unknown": (150, 150, 150),    # Gray
}


def _get_intensity_stats(image: np.ndarray, mask: np.ndarray) -> dict:
    """Compute intensity statistics within a mask region."""
    # Convert to grayscale if needed
    if len(image.shape) == 3:
        gray = np.mean(image, axis=2)
    else:
        gray = image.astype(float)

    pixels = gray[mask]
    if len(pixels) == 0:
        return {"mean": 0, "std": 0, "min": 0, "max": 0}

    return {
        "mean": float(np.mean(pixels)),
        "std": float(np.std(pixels)),
        "min": float(np.min(pixels)),
        "max": float(np.max(pixels)),
    }


def _get_shape_props(mask: np.ndarray) -> dict:
    """Compute shape properties from a binary mask."""
    labeled = label(mask.astype(int))
    props_list = regionprops(labeled)
    if not props_list:
        return {
            "area": 0, "eccentricity": 0, "solidity": 0,
            "extent": 0, "perimeter": 0, "aspect_ratio": 1,
        }

    # Use the largest connected component
    props = max(props_list, key=lambda p: p.area)

    # Aspect ratio from bounding box
    minr, minc, maxr, maxc = props.bbox
    height = maxr - minr
    width = maxc - minc
    aspect_ratio = max(height, width) / max(min(height, width), 1)

    return {
        "area": props.area,
        "eccentricity": props.eccentricity if hasattr(props, "eccentricity") else 0,
        "solidity": props.solidity if hasattr(props, "solidity") else 0,
        "extent": props.extent if hasattr(props, "extent") else 0,
        "perimeter": props.perimeter if hasattr(props, "perimeter") else 0,
        "aspect_ratio": aspect_ratio,
    }


def classify_segment(
    mask: np.ndarray,
    image: np.ndarray,
    all_classifications: Optional[list] = None,
) -> dict:
    """
    Classify a single segment based on shape and intensity heuristics.

    Args:
        mask: Binary mask (H, W) boolean array
        image: Original image (H, W, 3) RGB
        all_classifications: Previous classifications (for adjacency checks)

    Returns:
        dict with category, confidence, and feature details
    """
    intensity = _get_intensity_stats(image, mask)
    shape = _get_shape_props(mask)

    area = shape["area"]
    mean_i = intensity["mean"]
    std_i = intensity["std"]
    ecc = shape["eccentricity"]
    solidity = shape["solidity"]
    extent = shape["extent"]
    aspect = shape["aspect_ratio"]

    # Normalized intensity (0-1 scale assuming 0-255)
    norm_mean = mean_i / 255.0
    norm_std = std_i / 255.0

    category = "unknown"
    confidence = 0.3

    # Water: dark, large, smooth, low variance
    if norm_mean < 0.25 and norm_std < 0.08 and area > 500:
        category = "water"
        confidence = 0.8 + (0.15 if area > 5000 else 0) - (norm_std * 2)

    # Ship: small, elongated, bright, typically near water
    elif (50 < area < 3000 and aspect > 2.5 and norm_mean > 0.35
          and ecc > 0.85):
        category = "ship"
        confidence = 0.6

    # Road: elongated, medium intensity, thin
    elif (ecc > 0.9 and aspect > 4 and 0.2 < norm_mean < 0.65
          and norm_std < 0.15 and solidity < 0.6):
        category = "road"
        confidence = 0.55

    # Building: medium area, brighter, somewhat rectangular
    elif (100 < area < 10000 and norm_mean > 0.35
          and extent > 0.4 and solidity > 0.6):
        category = "building"
        confidence = 0.5 + (0.1 if extent > 0.6 else 0)

    # Vegetation: medium intensity, irregular, moderate variance
    elif (0.25 < norm_mean < 0.55 and norm_std > 0.06
          and solidity < 0.8 and area > 200):
        category = "vegetation"
        confidence = 0.45

    # Open land: large, medium intensity, low variance
    elif (area > 2000 and 0.2 < norm_mean < 0.55 and norm_std < 0.1):
        category = "open_land"
        confidence = 0.4

    return {
        "category": category,
        "confidence": min(confidence, 1.0),
        "intensity": intensity,
        "shape": shape,
    }


def classify_all(masks: list, image: np.ndarray) -> list:
    """
    Classify all segments.

    Args:
        masks: List of mask dicts from SAM (each has 'segmentation' key)
        image: Original RGB image

    Returns:
        List of dicts, each with mask info + classification
    """
    results = []
    for i, mask_info in enumerate(masks):
        seg_mask = mask_info["segmentation"]
        classification = classify_segment(seg_mask, image)

        results.append({
            "id": i,
            "area_px": mask_info["area"],
            "bbox": mask_info.get("bbox", []),
            "predicted_iou": mask_info.get("predicted_iou", 0),
            "stability_score": mask_info.get("stability_score", 0),
            "segmentation": seg_mask,
            **classification,
        })

        if (i + 1) % 100 == 0:
            logger.info("Classified %d / %d segments", i + 1, len(masks))

    logger.info("Classification complete: %d segments", len(results))

    # Summary
    from collections import Counter
    counts = Counter(r["category"] for r in results)
    for cat, count in sorted(counts.items()):
        logger.info("  %s: %d segments", cat, count)

    return results
