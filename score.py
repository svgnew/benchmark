#!/usr/bin/env python3
"""Standalone reproducible scorer for the svg.new 100-image vectorization benchmark.

Requires `rsvg-convert` (librsvg) on PATH.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import lpips
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import median_filter
from skimage.metrics import structural_similarity as ssim
from transformers import AutoImageProcessor, AutoModel

SHAPE_RE = re.compile(r"<(path|polygon|polyline|rect|circle|ellipse|line)\b", re.I)
GRAD_RE = re.compile(r"<(linearGradient|radialGradient)\b", re.I)
IMG_RE = re.compile(r"<image\b", re.I)
RENDER_SIZE = 768


def composite_over_white(img: Image.Image) -> np.ndarray:
    if img.mode == "RGBA":
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        return np.array(bg)
    return np.array(img.convert("RGB"))


def rasterize_svg(svg_path: Path, png_path: Path, size: int = RENDER_SIZE) -> None:
    if shutil.which("rsvg-convert"):
        cmd = ["rsvg-convert", "-w", str(size), "-h", str(size), "-b", "white", str(svg_path), "-o", str(png_path)]
    elif shutil.which("resvg"):
        cmd = ["resvg", "--width", str(size), "--height", str(size), str(svg_path), str(png_path)]
    else:
        raise RuntimeError("Neither `rsvg-convert` nor `resvg` found on PATH.")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to rasterize {svg_path}: {res.stderr.strip()}")


def count_speckles(orig: np.ndarray, rend: np.ndarray, edge_thresh: float = 30.0, src_thresh: float = 20.0) -> int:
    o = orig.astype(np.float64)
    r = rend.astype(np.float64)
    smoothed = np.stack([median_filter(r[:, :, c], size=3) for c in range(3)], axis=2)
    is_outlier = np.max(np.abs(r - smoothed), axis=2) > edge_thresh
    is_wrong = np.max(np.abs(o - r), axis=2) > src_thresh
    return int(np.sum(is_outlier & is_wrong))


def compute_scores(
    lpips_val: float,
    ssim_val: float,
    dino_val: float,
    shapes: int,
    byte_size: int,
    speckles: int,
    has_embedded_image: bool,
) -> dict[str, float]:
    ss = max(0.0, min(1.0, ssim_val))
    dn = max(0.0, min(1.0, dino_val))
    kb = byte_size / 1024.0

    lp_s = 100.0 * math.exp(-12.0 * lpips_val)
    ss_s = 100.0 * (ss ** 10)
    dn_s = 100.0 * (dn ** 6)
    fidelity = 0.45 * lp_s + 0.30 * ss_s + 0.25 * dn_s

    path_s = 100.0 / (1.0 + (max(1, shapes) / 800.0) ** 1.5) * math.exp(-max(0, speckles) / 80.0)
    kb_s = 100.0 / (1.0 + (kb / 300.0) ** 1.5)
    std_s = 0.0 if has_embedded_image else 100.0
    editability = 0.50 * path_s + 0.25 * kb_s + 0.25 * std_s
    overall = 0.0 if has_embedded_image else (0.75 * fidelity + 0.25 * editability)
    return {
        "fidelity": round(fidelity, 2),
        "editability": round(editability, 2),
        "overall": round(overall, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a directory of <slug>.svg files against svg.new benchmark inputs.")
    parser.add_argument("--svg-dir", type=Path, required=True, help="Directory containing <slug>.svg outputs")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--slug", help="Score only a single image slug")
    parser.add_argument("--out", type=Path, help="Optional JSON file to write scores")
    args = parser.parse_args()

    meta = json.loads((args.root / "results.json").read_text(encoding="utf-8"))
    if args.slug:
        meta = [row for row in meta if row["slug"] == args.slug]

    lpips_fn = lpips.LPIPS(net="alex", verbose=False)
    dino_proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    dino_model = AutoModel.from_pretrained("facebook/dinov2-base").eval()

    def run_lpips(a: np.ndarray, b: np.ndarray) -> float:
        ta = torch.from_numpy(a.copy()).float().div(255.0).mul(2.0).sub(1.0).permute(2, 0, 1).unsqueeze(0)
        tb = torch.from_numpy(b.copy()).float().div(255.0).mul(2.0).sub(1.0).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            return float(lpips_fn(ta, tb).item())

    def run_dino(a: np.ndarray, b: np.ndarray) -> float:
        inputs = dino_proc(images=[Image.fromarray(a), Image.fromarray(b)], return_tensors="pt")
        with torch.no_grad():
            feats = dino_model(**inputs).last_hidden_state[:, 1:, :].mean(dim=1)
            feats = torch.nn.functional.normalize(feats, dim=-1)
            return max(0.0, min(1.0, float(torch.nn.functional.cosine_similarity(feats[0:1], feats[1:2]).item())))

    scores: list[float] = []
    scored_rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for row in meta:
            slug = row["slug"]
            svg_path = args.svg_dir / f"{slug}.svg"
            if not svg_path.is_file():
                continue
            orig_img = Image.open(args.root / "inputs" / row["file"])
            if orig_img.size != (RENDER_SIZE, RENDER_SIZE):
                orig_img = orig_img.resize((RENDER_SIZE, RENDER_SIZE), Image.Resampling.LANCZOS)
            orig_arr = composite_over_white(orig_img)

            txt = svg_path.read_text(encoding="utf-8", errors="replace")
            has_img = bool(IMG_RE.search(txt))
            shapes = max(1, len(SHAPE_RE.findall(txt)))
            grads = len(GRAD_RE.findall(txt))
            byte_size = svg_path.stat().st_size

            png_path = tmp / f"{slug}.png"
            rasterize_svg(svg_path, png_path, RENDER_SIZE)
            rend_arr = composite_over_white(Image.open(png_path))

            lp_v = run_lpips(orig_arr, rend_arr)
            ss_v = float(ssim(orig_arr, rend_arr, channel_axis=2, data_range=255))
            dn_v = run_dino(orig_arr, rend_arr)
            mse_v = float(np.mean((orig_arr.astype(np.float64) - rend_arr.astype(np.float64)) ** 2))
            spk = count_speckles(orig_arr, rend_arr)
            sc = compute_scores(lp_v, ss_v, dn_v, shapes, byte_size, spk, has_img)
            scores.append(sc["overall"])
            scored_rows.append({
                "slug": slug,
                "category": row["category"],
                **sc,
                "shapes": shapes,
                "gradients": grads,
                "bytes": byte_size,
                "speckles": spk,
                "lpips": round(lp_v, 5),
                "ssim": round(ss_v, 5),
                "dino": round(dn_v, 5),
                "mse": round(mse_v, 2),
                "has_embedded_image": has_img,
            })

    if scores:
        print(f"Scored {len(scores)} files — Mean Balanced (75/25): {sum(scores) / len(scores):.2f}")
    if args.out:
        args.out.write_text(json.dumps(scored_rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
