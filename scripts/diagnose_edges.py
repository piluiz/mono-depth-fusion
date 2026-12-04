#!/usr/bin/env python3
"""Does Depth Anything hold edge information that a fusion network could use?

Compares, on the test split with a coarse LiDAR:
  - the coarse LiDAR (bilinearly upsampled)
  - Depth Anything with one per-frame scale + shift fit to that LiDAR (the model's alignment)
  - Depth Anything with a *local* scale + shift fit to that LiDAR (a realistic, non-learned fusion)
  - Depth Anything with a local scale + shift fit to the FARO ground truth (an oracle)

The oracle may rescale Depth Anything freely within each window but cannot move its edges.
If even the oracle has poor boundary error, Depth Anything's edges are misplaced and no
fusion network can recover them from it. If the oracle is far better than the LiDAR, the
information exists and a better network should be able to extract it.

Local fits use guided-filter moments (box-filtered means), so there are no tile seams.
"""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training_code.neuralnetwork import fit_metric_alignment
from training_code.train import DepthFusionDataset, boundary_mask


def local_affine(x, y, valid, radius, eps=1e-4):
    """Per-pixel least-squares y ~ a*x + b over a (2r+1)^2 window of valid pixels."""
    box = lambda v: cv2.boxFilter(v, -1, (2 * radius + 1,) * 2, normalize=True,
                                  borderType=cv2.BORDER_REFLECT)
    w = valid.astype(np.float32)
    n = np.maximum(box(w), 1e-6)
    mx, my = box(w * x) / n, box(w * y) / n
    var = box(w * x * x) / n - mx * mx
    cov = box(w * x * y) / n - mx * my
    a = cov / (var + eps)
    b = my - a * mx
    # Smooth the coefficients, as in the guided filter, then apply at every pixel.
    a, b = box(a), box(b)
    supported = box(w) > 0.05
    return np.where(supported, a * x + b, 0).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lidar-size", type=int, nargs=2, default=(16, 12), metavar=("W", "H"))
    parser.add_argument("--radii", type=int, nargs="+", default=(60, 30),
                        help="Local window radii in full-resolution pixels")
    parser.add_argument("--limit", type=int, help="Evaluate at most this many frames")
    args = parser.parse_args()

    data = DepthFusionDataset("test", lidar_size=tuple(args.lidar_size))
    count = len(data) if args.limit is None else min(args.limit, len(data))
    methods = ["coarse LiDAR", "DA global fit to LiDAR"]
    for r in args.radii:
        methods += [f"DA local fit to LiDAR (r={r})", f"DA local fit to GT, oracle (r={r})"]
    err = {m: [0.0, 0.0] for m in methods}  # [all-pixel error sum, boundary error sum]
    n_all = n_edge = 0

    for i in tqdm(range(count), desc="Frames", unit="frame"):
        s = data[i]
        gt = s["ground_truth"][0].numpy()
        lidar = s["lidar"][0].numpy()
        mono = s["depth_anything"][0].numpy()
        valid = gt > 0
        edges = boundary_mask(s["ground_truth"][None], s["gt_valid"][None])[0, 0].numpy()
        scale, shift = fit_metric_alignment(s["alignment_reference"][None])
        preds = {"coarse LiDAR": lidar,
                 "DA global fit to LiDAR": np.maximum(scale.item() * mono + shift.item(), 0)}
        for r in args.radii:
            preds[f"DA local fit to LiDAR (r={r})"] = local_affine(mono, lidar, (lidar > 0) & (mono > 0), r)
            preds[f"DA local fit to GT, oracle (r={r})"] = local_affine(mono, gt, valid & (mono > 0), r)
        for m, p in preds.items():
            delta = np.abs(p - gt)
            err[m][0] += delta[valid].sum()
            err[m][1] += delta[edges].sum()
        n_all += valid.sum()
        n_edge += edges.sum()

    print(f"\n{count} test frames, {args.lidar_size[0]}x{args.lidar_size[1]} LiDAR\n")
    print(f"{'method':<34}{'MAE (cm)':>10}{'boundary MAE (cm)':>20}")
    for m in methods:
        print(f"{m:<34}{100 * err[m][0] / n_all:>10.2f}{100 * err[m][1] / n_edge:>20.2f}")


if __name__ == "__main__":
    main()
