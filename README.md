# 🛰️ sat-sam

Satellite image analysis powered by Meta's [Segment Anything Model 2 (SAM2)](https://github.com/facebookresearch/segment-anything-2). Automatically segments overhead imagery and classifies regions into buildings, roads, water bodies, ships, vegetation, and open land using shape and intensity heuristics. Generates statistical reports, color-coded overlays, and exports to CSV/GeoJSON.

## Quick Start

```bash
pip install -r requirements.txt
python scripts/run_analysis.py --image path/to/satellite.jpg --visualize
open results/                   # overlay images + report.txt
```

## Example Output

Given a 1440×1440 KH-7 spy satellite image of Tallinn (1965, 60cm/pixel), the tool produces:

- **report.txt** — segment counts, area percentages, building density, ship count
- **overlay.png** — original image with color-coded masks (blue=water, red=buildings, yellow=roads, green=vegetation, orange=ships)
- **outlines.png** — segment boundaries drawn on the original
- **density.png** — heatmap showing segment concentration
- **Per-category layers** — individual PNGs for each class
- **segments.csv** — per-segment stats (area, shape, intensity, classification)

## Architecture

```
┌─────────────┐    ┌──────────────┐    ┌──────────────┐
│  Input Image │───▶│  SAM2 / SAM  │───▶│    Masks     │
│  (any size)  │    │  Auto-Mask   │    │  (N segments)│
└─────────────┘    │  Generator   │    └──────┬───────┘
                   └──────────────┘           │
                          ┌───────────────────┘
                          ▼
                   ┌──────────────┐    ┌──────────────┐
                   │  Classifier  │───▶│   Segments    │
                   │  (heuristic) │    │  + categories │
                   └──────────────┘    └──────┬───────┘
                                              │
                    ┌─────────────┬────────────┼────────────┐
                    ▼             ▼            ▼            ▼
              ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐
              │  Stats   │ │ Overlay  │ │   CSV    │ │ GeoJSON  │
              │  Report  │ │  Images  │ │  Export  │ │  Export  │
              └──────────┘ └──────────┘ └──────────┘ └──────────┘
```

## CLI Usage

```bash
python scripts/run_analysis.py \
    --image satellite.jpg \
    --resolution 0.6 \
    --output results/ \
    --model sam2_hiera_tiny \
    --device cpu \
    --points-per-side 64 \
    --min-area 100 \
    --visualize \
    --export-csv \
    --export-geojson
```

| Argument | Default | Description |
|---|---|---|
| `--image` | *required* | Input satellite image |
| `--resolution` | `0.6` | Meters per pixel |
| `--output` | `results/` | Output directory |
| `--model` | `sam2_hiera_tiny` | Model variant (see below) |
| `--device` | `cpu` | `cpu`, `cuda`, or `mps` |
| `--points-per-side` | `32` | Grid density for auto-mask (higher = more segments) |
| `--min-area` | `100` | Minimum segment area in pixels |
| `--visualize` | off | Generate overlay images |
| `--export-csv` | off | Export segment stats as CSV |
| `--export-geojson` | off | Export segments as GeoJSON polygons |

## Web UI

```bash
pip install flask
python scripts/run_server.py
# Open http://localhost:5000
```

Drag and drop a satellite image for instant analysis.

## Supported Models

| Model | Package | Size | RAM | Best For |
|---|---|---|---|---|
| `sam2_hiera_tiny` | segment-anything-2 | ~40MB | ~2GB | **Default** — fast, good quality |
| `sam2_hiera_small` | segment-anything-2 | ~80MB | ~3GB | Better quality |
| `sam2_hiera_base` | segment-anything-2 | ~160MB | ~5GB | Best SAM2 quality |
| `sam_vit_b` | segment-anything | ~375MB | ~4GB | Fallback — original SAM |
| `sam_vit_l` | segment-anything | ~1.2GB | ~8GB | Higher quality original |
| `sam_vit_h` | segment-anything | ~2.5GB | ~12GB | Highest quality (needs GPU) |

## Performance Notes

- **CPU (ARM64, 15GB RAM):** `sam2_hiera_tiny` runs in ~2-5 min for 1440×1440
- **CUDA GPU:** 10-30 seconds depending on model size
- **Apple Silicon (MPS):** ~1-2 min for tiny model
- Classification and visualization add ~5-10 seconds regardless of device
- Model checkpoints auto-download on first run (~40MB for tiny)

## Classification Heuristics

Segments are classified using shape (eccentricity, solidity, extent, aspect ratio) and intensity (mean, std) properties from the original image:

- **Water** — dark, low variance, large area, smooth edges
- **Buildings** — bright, medium area, rectangular, high variance
- **Roads** — elongated, medium brightness, thin
- **Vegetation** — medium brightness, irregular, moderate variance
- **Ships** — small, very elongated, bright, near water
- **Open Land** — large, medium brightness, low variance

## License

MIT
