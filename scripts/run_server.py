#!/usr/bin/env python3
"""Simple Flask web UI for drag-and-drop satellite image analysis."""

import io
import json
import logging
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from flask import Flask, request, jsonify, send_file, render_template_string
except ImportError:
    print("Flask not installed. Run: pip install flask")
    sys.exit(1)

from sat_sam.segment import run_segmentation
from sat_sam.classify import classify_all
from sat_sam.stats import generate_report, get_summary_dict
from sat_sam.visualize import create_overlay
from sat_sam.export import export_csv

import cv2
import numpy as np

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>sat-sam — Satellite Image Analyzer</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body { font-family: -apple-system, sans-serif; background: #1a1a2e; color: #e0e0e0; }
        .container { max-width: 900px; margin: 0 auto; padding: 2rem; }
        h1 { color: #00d4ff; margin-bottom: 0.5rem; }
        .subtitle { color: #888; margin-bottom: 2rem; }
        .dropzone {
            border: 2px dashed #444; border-radius: 12px; padding: 3rem;
            text-align: center; cursor: pointer; transition: all 0.3s;
            margin-bottom: 2rem;
        }
        .dropzone:hover, .dropzone.dragover { border-color: #00d4ff; background: rgba(0,212,255,0.05); }
        .dropzone input { display: none; }
        .settings { display: flex; gap: 1rem; flex-wrap: wrap; margin-bottom: 1.5rem; }
        .settings label { display: flex; flex-direction: column; gap: 0.3rem; }
        .settings select, .settings input { padding: 0.5rem; background: #2a2a3e; border: 1px solid #444;
            color: #e0e0e0; border-radius: 6px; }
        button { padding: 0.8rem 2rem; background: #00d4ff; color: #1a1a2e; border: none;
            border-radius: 8px; font-size: 1rem; cursor: pointer; font-weight: bold; }
        button:disabled { opacity: 0.5; cursor: not-allowed; }
        .results { margin-top: 2rem; }
        .results img { max-width: 100%; border-radius: 8px; margin: 1rem 0; }
        pre { background: #2a2a3e; padding: 1rem; border-radius: 8px; overflow-x: auto;
            font-size: 0.85rem; line-height: 1.5; }
        .loading { display: none; color: #00d4ff; font-style: italic; }
    </style>
</head>
<body>
<div class="container">
    <h1>🛰️ sat-sam</h1>
    <p class="subtitle">Satellite Image Analysis with Meta SAM2</p>

    <div class="dropzone" id="dropzone" onclick="document.getElementById('fileInput').click()">
        <p>📁 Drop a satellite image here or click to browse</p>
        <input type="file" id="fileInput" accept="image/*">
    </div>

    <div class="settings">
        <label>Model <select id="model">
            <option value="sam2_hiera_tiny">SAM2 Tiny</option>
            <option value="sam_vit_b">SAM ViT-B</option>
        </select></label>
        <label>Resolution (m/px) <input type="number" id="resolution" value="0.6" step="0.1" min="0.1"></label>
        <label>Points/side <input type="number" id="points" value="32" step="8" min="8"></label>
        <label>Min area (px) <input type="number" id="minarea" value="100" step="50" min="10"></label>
    </div>

    <button id="analyzeBtn" onclick="analyze()" disabled>Analyze</button>
    <p class="loading" id="loading">⏳ Running analysis... this may take a few minutes on CPU.</p>

    <div class="results" id="results"></div>
</div>
<script>
    const dropzone = document.getElementById('dropzone');
    const fileInput = document.getElementById('fileInput');
    const analyzeBtn = document.getElementById('analyzeBtn');
    let selectedFile = null;

    ['dragenter','dragover'].forEach(e => dropzone.addEventListener(e, ev => {
        ev.preventDefault(); dropzone.classList.add('dragover');
    }));
    ['dragleave','drop'].forEach(e => dropzone.addEventListener(e, ev => {
        ev.preventDefault(); dropzone.classList.remove('dragover');
    }));
    dropzone.addEventListener('drop', ev => {
        selectedFile = ev.dataTransfer.files[0];
        dropzone.innerHTML = '<p>✅ ' + selectedFile.name + '</p>';
        analyzeBtn.disabled = false;
    });
    fileInput.addEventListener('change', () => {
        selectedFile = fileInput.files[0];
        dropzone.innerHTML = '<p>✅ ' + selectedFile.name + '</p>';
        analyzeBtn.disabled = false;
    });

    async function analyze() {
        if (!selectedFile) return;
        analyzeBtn.disabled = true;
        document.getElementById('loading').style.display = 'block';
        document.getElementById('results').innerHTML = '';

        const form = new FormData();
        form.append('image', selectedFile);
        form.append('model', document.getElementById('model').value);
        form.append('resolution', document.getElementById('resolution').value);
        form.append('points_per_side', document.getElementById('points').value);
        form.append('min_area', document.getElementById('minarea').value);

        try {
            const resp = await fetch('/analyze', { method: 'POST', body: form });
            const data = await resp.json();
            let html = '<pre>' + data.report + '</pre>';
            if (data.overlay_url) {
                html += '<h3>Overlay</h3><img src="' + data.overlay_url + '">';
            }
            document.getElementById('results').innerHTML = html;
        } catch (e) {
            document.getElementById('results').innerHTML = '<p style="color:red">Error: ' + e + '</p>';
        }
        document.getElementById('loading').style.display = 'none';
        analyzeBtn.disabled = false;
    }
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/analyze", methods=["POST"])
def analyze():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    model = request.form.get("model", "sam2_hiera_tiny")
    resolution = float(request.form.get("resolution", 0.6))
    points_per_side = int(request.form.get("points_per_side", 32))
    min_area = int(request.form.get("min_area", 100))

    # Save uploaded file
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        file.save(tmp.name)
        tmp_path = tmp.name

    try:
        masks, image = run_segmentation(
            image_path=tmp_path,
            model_name=model,
            device_str="cpu",
            points_per_side=points_per_side,
            min_mask_region_area=min_area,
        )
        segments = classify_all(masks, image)
        report = generate_report(segments, tmp_path, image.shape, resolution)

        # Generate overlay
        overlay = create_overlay(image, segments)
        overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
        _, buf = cv2.imencode(".png", overlay_bgr)

        # Save overlay to temp
        overlay_path = tmp_path.replace(".jpg", "_overlay.png")
        cv2.imwrite(overlay_path, overlay_bgr)

        return jsonify({
            "report": report,
            "overlay_url": f"/overlay?path={overlay_path}",
            "summary": get_summary_dict(segments, image.shape, resolution),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        os.unlink(tmp_path)


@app.route("/overlay")
def overlay():
    path = request.args.get("path")
    if path and os.path.exists(path):
        return send_file(path, mimetype="image/png")
    return "Not found", 404


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Starting sat-sam server on http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=True)
