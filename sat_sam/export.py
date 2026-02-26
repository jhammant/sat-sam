"""Export segments to GeoJSON, CSV, and annotated images."""

import csv
import json
import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def export_csv(segments: list, output_path: str, resolution: float = 0.6):
    """Export segment statistics to CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "id", "category", "confidence", "area_px", "area_m2",
        "bbox_x", "bbox_y", "bbox_w", "bbox_h",
        "mean_intensity", "std_intensity",
        "eccentricity", "solidity", "extent", "aspect_ratio",
        "predicted_iou", "stability_score",
    ]

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for seg in segments:
            bbox = seg.get("bbox", [0, 0, 0, 0])
            row = {
                "id": seg["id"],
                "category": seg["category"],
                "confidence": f"{seg['confidence']:.3f}",
                "area_px": seg["area_px"],
                "area_m2": f"{seg['area_px'] * resolution ** 2:.1f}",
                "bbox_x": bbox[0] if len(bbox) > 0 else 0,
                "bbox_y": bbox[1] if len(bbox) > 1 else 0,
                "bbox_w": bbox[2] if len(bbox) > 2 else 0,
                "bbox_h": bbox[3] if len(bbox) > 3 else 0,
                "mean_intensity": f"{seg['intensity']['mean']:.1f}",
                "std_intensity": f"{seg['intensity']['std']:.1f}",
                "eccentricity": f"{seg['shape']['eccentricity']:.3f}",
                "solidity": f"{seg['shape']['solidity']:.3f}",
                "extent": f"{seg['shape']['extent']:.3f}",
                "aspect_ratio": f"{seg['shape']['aspect_ratio']:.2f}",
                "predicted_iou": f"{seg['predicted_iou']:.3f}",
                "stability_score": f"{seg['stability_score']:.3f}",
            }
            writer.writerow(row)

    logger.info("Exported %d segments to %s", len(segments), path)


def export_geojson(
    segments: list,
    output_path: str,
    resolution: float = 0.6,
    origin: Optional[tuple] = None,
):
    """
    Export segments as GeoJSON.

    Without georeferencing info, coordinates are in pixel space.
    If origin (lon, lat) is provided, coordinates are approximate WGS84.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    features = []
    for seg in segments:
        mask = seg["segmentation"].astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            continue

        # Use largest contour
        contour = max(contours, key=cv2.contourArea)

        # Simplify contour to reduce point count
        epsilon = 0.01 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)

        # Convert to coordinate list
        coords = []
        for point in approx:
            px, py = float(point[0][0]), float(point[0][1])
            if origin:
                # Rough conversion: 1 degree lat ≈ 111,320m
                lon = origin[0] + (px * resolution) / (111320 * np.cos(np.radians(origin[1])))
                lat = origin[1] - (py * resolution) / 111320
                coords.append([lon, lat])
            else:
                coords.append([px, py])

        # Close the polygon
        if coords and coords[0] != coords[-1]:
            coords.append(coords[0])

        if len(coords) < 4:
            continue

        feature = {
            "type": "Feature",
            "properties": {
                "id": seg["id"],
                "category": seg["category"],
                "confidence": round(seg["confidence"], 3),
                "area_px": seg["area_px"],
                "area_m2": round(seg["area_px"] * resolution ** 2, 1),
            },
            "geometry": {
                "type": "Polygon",
                "coordinates": [coords],
            },
        }
        features.append(feature)

    geojson = {
        "type": "FeatureCollection",
        "features": features,
    }

    with open(path, "w") as f:
        json.dump(geojson, f, indent=2)

    logger.info("Exported %d features to %s", len(features), path)
