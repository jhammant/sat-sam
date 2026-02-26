"""Generate visualization overlays for classified segments."""

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from .classify import CATEGORY_COLORS

logger = logging.getLogger(__name__)


def create_overlay(
    image: np.ndarray,
    segments: list,
    alpha: float = 0.4,
) -> np.ndarray:
    """
    Create color-coded mask overlay on the original image.

    Args:
        image: Original RGB image (H, W, 3)
        segments: Classified segments list
        alpha: Overlay transparency (0=transparent, 1=opaque)

    Returns:
        Overlay image (H, W, 3) uint8
    """
    overlay = image.copy()
    mask_layer = np.zeros_like(image)

    for seg in segments:
        color = CATEGORY_COLORS.get(seg["category"], (150, 150, 150))
        binary_mask = seg["segmentation"]
        mask_layer[binary_mask] = color

    # Blend
    result = cv2.addWeighted(overlay, 1 - alpha, mask_layer, alpha, 0)
    return result


def create_outlines(
    image: np.ndarray,
    segments: list,
    thickness: int = 1,
) -> np.ndarray:
    """Create segment outline overlay."""
    result = image.copy()

    for seg in segments:
        color = CATEGORY_COLORS.get(seg["category"], (150, 150, 150))
        binary_mask = seg["segmentation"].astype(np.uint8) * 255
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(result, contours, -1, color, thickness)

    return result


def create_category_layer(
    image: np.ndarray,
    segments: list,
    category: str,
    alpha: float = 0.5,
) -> np.ndarray:
    """Create overlay showing only one category."""
    overlay = image.copy()
    mask_layer = np.zeros_like(image)
    color = CATEGORY_COLORS.get(category, (150, 150, 150))

    for seg in segments:
        if seg["category"] == category:
            mask_layer[seg["segmentation"]] = color

    return cv2.addWeighted(overlay, 1 - alpha, mask_layer, alpha, 0)


def create_density_heatmap(
    image: np.ndarray,
    segments: list,
    kernel_size: int = 51,
) -> np.ndarray:
    """Create a heatmap of segment density."""
    h, w = image.shape[:2]
    density = np.zeros((h, w), dtype=np.float32)

    for seg in segments:
        density[seg["segmentation"]] += 1

    # Blur for smooth heatmap
    density = cv2.GaussianBlur(density, (kernel_size, kernel_size), 0)

    # Normalize
    if density.max() > 0:
        density = density / density.max()

    # Apply colormap
    heatmap = plt.cm.hot(density)[:, :, :3]
    heatmap = (heatmap * 255).astype(np.uint8)

    # Blend with original
    result = cv2.addWeighted(image, 0.5, heatmap, 0.5, 0)
    return result


def create_legend(categories: list, output_path: str):
    """Create a standalone legend image."""
    fig, ax = plt.subplots(figsize=(3, len(categories) * 0.4 + 0.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, len(categories))
    ax.axis("off")

    for i, cat in enumerate(categories):
        color = np.array(CATEGORY_COLORS.get(cat, (150, 150, 150))) / 255.0
        y = len(categories) - 1 - i
        ax.add_patch(plt.Rectangle((0.05, y + 0.15), 0.15, 0.7, color=color))
        ax.text(0.25, y + 0.5, cat.replace("_", " ").title(),
                va="center", fontsize=10)

    fig.tight_layout()
    fig.savefig(output_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def save_all_visualizations(
    image: np.ndarray,
    segments: list,
    output_dir: str,
    prefix: str = "analysis",
):
    """Generate and save all visualization types."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    logger.info("Generating visualizations in %s", out)

    # 1. Color overlay
    overlay = create_overlay(image, segments)
    cv2.imwrite(str(out / f"{prefix}_overlay.png"),
                cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    logger.info("  Saved overlay")

    # 2. Outlines
    outlines = create_outlines(image, segments)
    cv2.imwrite(str(out / f"{prefix}_outlines.png"),
                cv2.cvtColor(outlines, cv2.COLOR_RGB2BGR))
    logger.info("  Saved outlines")

    # 3. Individual category layers
    categories_present = set(s["category"] for s in segments)
    for cat in categories_present:
        layer = create_category_layer(image, segments, cat)
        cv2.imwrite(str(out / f"{prefix}_{cat}.png"),
                    cv2.cvtColor(layer, cv2.COLOR_RGB2BGR))
    logger.info("  Saved %d category layers", len(categories_present))

    # 4. Density heatmap
    heatmap = create_density_heatmap(image, segments)
    cv2.imwrite(str(out / f"{prefix}_density.png"),
                cv2.cvtColor(heatmap, cv2.COLOR_RGB2BGR))
    logger.info("  Saved density heatmap")

    # 5. Legend
    create_legend(list(categories_present), str(out / f"{prefix}_legend.png"))
    logger.info("  Saved legend")

    logger.info("All visualizations saved to %s", out)
