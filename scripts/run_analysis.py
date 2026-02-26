#!/usr/bin/env python3
"""Main CLI entry point for satellite image analysis with SAM."""

import argparse
import logging
import sys
import time
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sat_sam.segment import run_segmentation, ALL_MODELS
from sat_sam.classify import classify_all
from sat_sam.stats import generate_report
from sat_sam.visualize import save_all_visualizations
from sat_sam.export import export_csv, export_geojson


def main():
    parser = argparse.ArgumentParser(
        description="Satellite image analysis with Meta SAM2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic analysis with visualization
  python scripts/run_analysis.py --image satellite.jpg --visualize

  # High-res analysis with CSV export
  python scripts/run_analysis.py --image satellite.jpg \\
      --resolution 0.6 --points-per-side 64 --export-csv

  # Use original SAM on CPU
  python scripts/run_analysis.py --image satellite.jpg \\
      --model sam_vit_b --device cpu
        """,
    )
    parser.add_argument("--image", required=True, help="Input satellite image path")
    parser.add_argument("--resolution", type=float, default=0.6,
                        help="Meters per pixel (default: 0.6)")
    parser.add_argument("--output", default="results/",
                        help="Output directory (default: results/)")
    parser.add_argument("--model", default="sam2_hiera_tiny",
                        choices=list(ALL_MODELS.keys()),
                        help="SAM model variant (default: sam2_hiera_tiny)")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"],
                        help="Compute device (default: cpu)")
    parser.add_argument("--points-per-side", type=int, default=32,
                        help="Auto-mask grid density (default: 32, use 64 for high-res)")
    parser.add_argument("--min-area", type=int, default=100,
                        help="Minimum segment area in pixels (default: 100)")
    parser.add_argument("--visualize", action="store_true",
                        help="Generate overlay visualization images")
    parser.add_argument("--export-geojson", action="store_true",
                        help="Export segments as GeoJSON")
    parser.add_argument("--export-csv", action="store_true",
                        help="Export segment stats as CSV")
    parser.add_argument("--origin-lon", type=float, default=None,
                        help="Origin longitude for GeoJSON georeferencing")
    parser.add_argument("--origin-lat", type=float, default=None,
                        help="Origin latitude for GeoJSON georeferencing")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Verbose logging")

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger = logging.getLogger("sat-sam")

    # Validate input
    image_path = Path(args.image)
    if not image_path.exists():
        logger.error("Image not found: %s", image_path)
        sys.exit(1)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Segmentation
    logger.info("=" * 50)
    logger.info("Step 1: Segmentation")
    logger.info("=" * 50)
    t0 = time.time()

    masks, image = run_segmentation(
        image_path=str(image_path),
        model_name=args.model,
        device_str=args.device,
        points_per_side=args.points_per_side,
        min_mask_region_area=args.min_area,
    )

    t_seg = time.time() - t0
    logger.info("Segmentation completed in %.1fs — %d masks", t_seg, len(masks))

    # Step 2: Classification
    logger.info("=" * 50)
    logger.info("Step 2: Classification")
    logger.info("=" * 50)
    t0 = time.time()

    segments = classify_all(masks, image)

    t_cls = time.time() - t0
    logger.info("Classification completed in %.1fs", t_cls)

    # Step 3: Statistics
    logger.info("=" * 50)
    logger.info("Step 3: Statistics")
    logger.info("=" * 50)

    report = generate_report(
        segments=segments,
        image_path=str(image_path),
        image_shape=image.shape,
        resolution=args.resolution,
    )
    print("\n" + report + "\n")

    # Save report
    report_path = output_dir / "report.txt"
    with open(report_path, "w") as f:
        f.write(report)
    logger.info("Report saved to %s", report_path)

    # Step 4: Visualization
    if args.visualize:
        logger.info("=" * 50)
        logger.info("Step 4: Visualization")
        logger.info("=" * 50)
        t0 = time.time()

        save_all_visualizations(
            image=image,
            segments=segments,
            output_dir=str(output_dir),
            prefix=image_path.stem,
        )

        t_vis = time.time() - t0
        logger.info("Visualization completed in %.1fs", t_vis)

    # Step 5: Export
    if args.export_csv:
        csv_path = output_dir / "segments.csv"
        export_csv(segments, str(csv_path), resolution=args.resolution)

    if args.export_geojson:
        geojson_path = output_dir / "segments.geojson"
        origin = None
        if args.origin_lon is not None and args.origin_lat is not None:
            origin = (args.origin_lon, args.origin_lat)
        export_geojson(
            segments, str(geojson_path),
            resolution=args.resolution, origin=origin,
        )

    # Summary
    logger.info("=" * 50)
    logger.info("Done! Total time: segmentation=%.1fs, classification=%.1fs", t_seg, t_cls)
    logger.info("Results in: %s", output_dir)


if __name__ == "__main__":
    main()
