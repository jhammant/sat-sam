"""Generate statistics report from classified segments."""

from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional


def generate_report(
    segments: list,
    image_path: str,
    image_shape: tuple,
    resolution: float = 0.6,
) -> str:
    """
    Generate a text report of segment statistics.

    Args:
        segments: Classified segment list from classify_all()
        image_path: Path to the original image
        image_shape: (height, width) or (height, width, channels)
        resolution: Meters per pixel

    Returns:
        Formatted report string
    """
    h, w = image_shape[:2]
    total_pixels = h * w
    coverage_m = (w * resolution, h * resolution)
    area_km2 = (coverage_m[0] * coverage_m[1]) / 1e6

    # Category stats
    cat_segments = defaultdict(list)
    for seg in segments:
        cat_segments[seg["category"]].append(seg)

    cat_order = ["water", "building", "road", "vegetation", "ship", "open_land", "unknown"]

    lines = []
    lines.append("=" * 50)
    lines.append("  Satellite Image Analysis Report")
    lines.append("=" * 50)
    lines.append(f"Image: {Path(image_path).name} ({w}x{h}, {resolution}m/px)")
    lines.append(f"Coverage: ~{coverage_m[0]:.0f}m × {coverage_m[1]:.0f}m ({area_km2:.2f} km²)")
    lines.append("")
    lines.append(f"Total segments: {len(segments)}")
    lines.append("")
    lines.append("By category:")

    for cat in cat_order:
        segs = cat_segments.get(cat, [])
        if not segs:
            continue
        total_area = sum(s["area_px"] for s in segs)
        pct = (total_area / total_pixels) * 100
        area_real = total_area * (resolution ** 2) / 1e6
        label = cat.replace("_", " ").title()
        lines.append(
            f"  {label:<14s} {len(segs):>5d} segments, "
            f"{pct:>5.1f}% of area ({area_real:.3f} km²)"
        )

    lines.append("")
    lines.append("Largest structures:")
    top = sorted(segments, key=lambda s: s["area_px"], reverse=True)[:10]
    for i, seg in enumerate(top, 1):
        label = seg["category"].replace("_", " ").title()
        area_m2 = seg["area_px"] * (resolution ** 2)
        lines.append(f"  {i:>2d}. {area_m2:>10,.0f} m² — {label}")

    # Ship count
    ships = cat_segments.get("ship", [])
    lines.append("")
    lines.append(f"Ship count: ~{len(ships)} vessels detected")

    # Building density
    buildings = cat_segments.get("building", [])
    if area_km2 > 0:
        density = len(buildings) / area_km2
        lines.append(f"Building density: {len(buildings)} structures / {area_km2:.2f} km² = {density:.0f}/km²")

    # Road coverage
    roads = cat_segments.get("road", [])
    road_area = sum(s["area_px"] for s in roads)
    road_pct = (road_area / total_pixels) * 100
    lines.append(f"Road coverage: {road_pct:.1f}%")

    lines.append("")
    lines.append("=" * 50)

    return "\n".join(lines)


def get_summary_dict(segments: list, image_shape: tuple, resolution: float = 0.6) -> dict:
    """Return summary as a dictionary for programmatic use."""
    h, w = image_shape[:2]
    total_pixels = h * w

    cat_stats = {}
    for seg in segments:
        cat = seg["category"]
        if cat not in cat_stats:
            cat_stats[cat] = {"count": 0, "total_area_px": 0}
        cat_stats[cat]["count"] += 1
        cat_stats[cat]["total_area_px"] += seg["area_px"]

    for cat, stats in cat_stats.items():
        stats["area_pct"] = (stats["total_area_px"] / total_pixels) * 100
        stats["area_km2"] = stats["total_area_px"] * (resolution ** 2) / 1e6

    return {
        "image_size": (w, h),
        "resolution_m": resolution,
        "total_segments": len(segments),
        "categories": cat_stats,
    }
