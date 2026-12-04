"""Evaluate a saved fusion checkpoint and write its test_result folder."""
import argparse
from collections import defaultdict
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

from matplotlib.figure import Figure
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training_code.train import DepthFusionDataset, boundary_mask, local_detail_error
from training_code.neuralnetwork import (SCALE_FIELD_KEYS, fit_metric_alignment, load_checkpoint,
                                         local_aligned_depth, model_inputs)

# Baselines, none of them learned beyond a two-number fit:
#   LiDAR + global correction: one scale and offset fit to FARO on the training split, which
#     removes the ARKit LiDAR's systematic bias.
#   Aligned Depth Anything: one per-frame scale and shift fit to the LiDAR (DetailFusionNet's step 1).
#   Locally aligned Depth Anything: a per-pixel scale and shift fit between equally blurred
#     Depth Anything and LiDAR (ScaleFieldNet's starting point).
METHODS = ("Fusion network", "LiDAR", "LiDAR + global correction", "Stereo", "Depth Anything V2",
           "Aligned Depth Anything", "Locally aligned Depth Anything")


def fit_global_correction(lidar_points, lidar_size, frames=100, pixels=20000):
    """Least-squares FARO ~= a * LiDAR + b on a subsample of training frames and pixels."""
    train = DepthFusionDataset("train", lidar_points=lidar_points, lidar_size=lidar_size)
    xs, ys = [], []
    for i in range(0, len(train), max(1, len(train) // frames)):
        sample = train[i]
        lidar, truth = sample["lidar"][0].numpy(), sample["ground_truth"][0].numpy()
        use = np.flatnonzero((lidar > 0) & (truth > 0))
        pick = np.random.default_rng(i).choice(use, min(pixels, use.size), replace=False)
        xs.append(lidar.ravel()[pick])
        ys.append(truth.ravel()[pick])
    x, y = np.concatenate(xs), np.concatenate(ys)
    a, b = np.linalg.lstsq(np.column_stack((x, np.ones_like(x))), y, rcond=None)[0]
    return float(a), float(b)


def example_names(names):
    """Use a repeatable selection from distinct test videos."""
    videos = defaultdict(list)
    for name in names:
        videos[name.split("_", 1)[0]].append(name)
    rng = random.Random(42)
    chosen = [rng.choice(videos[v]) for v in rng.sample(sorted(videos), min(10, len(videos)))]
    if len(chosen) < min(10, len(names)):
        remaining = sorted(set(names) - set(chosen))
        chosen.extend(rng.sample(remaining, min(10 - len(chosen), len(remaining))))
    return {name: i for i, name in enumerate(chosen, 1)}


def comparison(path, name, rgb, truth, depths, native_lidar, names=METHODS):
    import matplotlib as mpl

    valid_lidar = native_lidar[native_lidar > 0]
    low, high = np.percentile(valid_lidar, [2, 98]) if valid_lidar.size else (0, 10)
    depth_map = mpl.colormaps["viridis"].with_extremes(bad="black")
    error_map = mpl.colormaps["magma"].with_extremes(bad="#aaaaaa")
    fig = Figure(figsize=(4 * len(depths), 12), layout="constrained")
    columns = 60
    half, width = columns // 2, columns // len(depths)
    grid = fig.add_gridspec(4, columns, height_ratios=[1.55, 1, 1, .055])

    def panel(row, col, width, title):
        ax = fig.add_subplot(grid[row, col:col + width])
        ax.set_axis_off()
        ax.set_title(title, fontsize=12)
        return ax

    def show_depth(ax, values):
        return ax.imshow(np.ma.masked_less_equal(values, 0), vmin=low, vmax=max(low + .001, high),
                         cmap=depth_map, interpolation="nearest")

    panel(0, 0, half, "Main camera").imshow(rgb)
    depth_image = show_depth(panel(0, half, half, "FARO ground truth"), truth)
    means = [values.mean() if values.count() else np.inf for _, values in depths]
    supported = np.count_nonzero(truth)
    for j, (depth, errors) in enumerate(depths):
        title = names[j]
        show_depth(panel(1, j * width, width, title), depth)
        ax = panel(2, j * width, width, title + " vs. FARO")
        error_image = ax.imshow(errors, cmap=error_map, vmin=0, vmax=10, interpolation="nearest")
        mae = means[j]
        winner = np.isfinite(mae) and mae == min(means)
        label = f"MAE {mae:.2f} cm" if np.isfinite(mae) else "MAE n/a"
        label += f"   |   coverage {errors.count() / supported:.0%}" if supported else "   |   coverage n/a"
        ax.text(.02, .03, ("Lowest " if winner else "") + label, transform=ax.transAxes,
                color="black" if winner else "white", fontsize=9, weight="bold" if winner else "normal",
                bbox=dict(facecolor="#ffda56" if winner else "#111111", edgecolor="none", pad=3))
    fig.colorbar(depth_image, cax=fig.add_subplot(grid[3, :half]), orientation="horizontal",
                 extend="both", label="Depth (m)  ·  black = missing depth")
    fig.colorbar(error_image, cax=fig.add_subplot(grid[3, half:]), orientation="horizontal",
                 extend="max", label="Absolute error (cm)  ·  gray = no comparison")
    fig.suptitle(f"Test frame {name}", fontsize=16)
    fig.savefig(path, dpi=130)


# The baselines that are hardest to beat, shown next to ours in the right-hand panel.
CLOSE_COMPARISON = ("LiDAR", "LiDAR + global correction", "Locally aligned Depth Anything")


def error_chart(path, names, frame_means, coverage, frames, win_rates):
    """Left: every method. Right: ours against the strongest baselines, with win rates."""
    fig = Figure(figsize=(13, 5.6), layout="constrained")
    full, close = fig.subplots(1, 2, width_ratios=(1.35, 1))
    wrap = {"LiDAR + global correction": "LiDAR +\nglobal\ncorrection",
            "Depth Anything V2": "Depth\nAnything V2",
            "Aligned Depth Anything": "Aligned\nDepth\nAnything",
            "Locally aligned Depth Anything": "Locally\naligned\nDepth Anything"}
    label = lambda n: n.replace(" (", "\n(") if n == names[0] else wrap.get(n, n)

    def bars(axis, picks, title, wins=False):
        values = [np.mean(frame_means[i]) if frame_means[i] else np.nan for i in picks]
        spread = [np.std(frame_means[i]) if frame_means[i] else np.nan for i in picks]
        colors = ["#d95f02" if i == 0 else "#7f9fbf" for i in picks]
        x = np.arange(len(picks))
        axis.bar(x, values, width=.62, color=colors)
        axis.errorbar(x, values, yerr=spread, fmt="none", ecolor="black", capsize=4, lw=1)
        top = np.nanmax(np.add(values, spread))
        for xi, v, s in zip(x, values, spread):
            if np.isfinite(v):  # label above the whisker so small bars stay readable
                axis.text(xi, v + s + .02 * top, f"{v:.2f}", ha="center", va="bottom",
                          fontsize=10, weight="bold")
        ticks = [label(names[i]) for i in picks]
        if wins:
            ticks = [t if i == 0 or not np.isfinite(win_rates[i])
                     else f"{t}\n\nours better on\n{win_rates[i]:.0%} of frames" for t, i in zip(ticks, picks)]
        axis.set_xticks(x, ticks, fontsize=9)
        axis.set_ylim(0, top * 1.12)
        axis.set_ylabel("Mean absolute error per frame (cm)")
        axis.set_title(title, fontsize=12)
        axis.grid(axis="y", alpha=.25)
        axis.set_axisbelow(True)

    bars(full, range(len(names)), f"All methods, {frames} test frames")
    close_picks = [0] + [names.index(m) for m in CLOSE_COMPARISON]
    bars(close, close_picks, "Ours vs. the strongest baselines", wins=True)
    fig.supxlabel("Bars: mean of per-frame MAE. Whiskers: ±1 standard deviation across frames. "
                  f"Stereo covers {coverage[names.index('Stereo')]:.0%} of pixels; all others 100%.",
                  fontsize=8.5)
    fig.savefig(path, dpi=150)


def detail_error_sum(depth, truth, valid):
    """Absolute local-detail error in meters, removing the masked 9x9 mean residual."""
    residual = torch.from_numpy(depth - truth)[None, None]
    mask = torch.from_numpy(valid)[None, None]
    return local_detail_error(residual, mask).item()


@torch.inference_mode()
def evaluate_on_test(checkpoint, device="cpu"):
    checkpoint = Path(checkpoint)
    run = checkpoint.parent
    model, saved = load_checkpoint(checkpoint, device)
    lidar_points, lidar_size = saved.get("lidar_points"), saved.get("lidar_size")
    dataset = DepthFusionDataset("test", lidar_points=lidar_points, lidar_size=lidar_size)
    selected = example_names(dataset.names)
    names = (f"Ours ({saved['model']})", *METHODS[1:])
    paired = []  # per frame: each method's MAE, NaN where it has no valid pixels
    n = len(METHODS)
    counts = np.zeros(n, dtype=np.int64)
    totals = np.zeros(n)
    squares = np.zeros(n)
    frame_means = [[] for _ in METHODS]
    edge_error = np.zeros(n)
    edge_count = np.zeros(n, dtype=np.int64)
    detail_error = np.zeros(n)
    gt_count = 0
    output = run / "test_result"
    output.mkdir(exist_ok=True)
    if lidar_size is not None:
        lidar_mode = f"{lidar_size[0]}x{lidar_size[1]} low-resolution LiDAR"
    elif lidar_points is not None:
        lidar_mode = f"{lidar_points} sparse LiDAR points"
    else:
        lidar_mode = "full LiDAR"
    print(f"Evaluating {checkpoint.name} on {len(dataset)} test frames ({lidar_mode})", flush=True)
    correction = fit_global_correction(lidar_points, lidar_size)
    print(f"Global LiDAR correction from training frames: FARO = {correction[0]:.4f} * LiDAR "
          f"{100 * correction[1]:+.2f} cm", flush=True)
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        for batch in DataLoader(dataset, batch_size=1):
            inputs, reference = model_inputs(batch, device, model.input_keys)
            prediction = model(inputs, reference)[0, 0].cpu().numpy()
            edges = boundary_mask(batch["ground_truth"], batch["gt_valid"])
            name = batch["name"][0]
            truth = batch["ground_truth"][0, 0].numpy()
            edge = edges[0, 0].numpy()
            valid_gt = truth > 0
            gt_count += valid_gt.sum()
            mono = batch["depth_anything"]
            lidar = batch["lidar"][0, 0].numpy()
            scale, shift = fit_metric_alignment(batch["alignment_reference"])
            aligned = torch.where(mono > 0, (scale * mono + shift).clamp_min(0), 0.)
            local = local_aligned_depth(torch.cat([batch[k] for k in SCALE_FIELD_KEYS], 1))
            corrected = np.where(lidar > 0, correction[0] * lidar + correction[1], 0)
            depths = (prediction, lidar, corrected, batch["stereo"][0, 0].numpy(), mono[0, 0].numpy(),
                      aligned[0, 0].numpy(), local[0, 0].numpy())
            panels = []
            frame_row = np.full(n, np.nan)
            for j, depth in enumerate(depths):
                if not np.isfinite(depth).all():
                    raise ValueError(f"Nonfinite {METHODS[j]} depth in {name}")
                valid = valid_gt if j == 0 else valid_gt & (depth > 0)
                delta = np.abs(depth.astype(np.float64) - truth) * 100
                edge_valid = edge & valid
                edge_error[j] += delta[edge_valid].sum()
                edge_count[j] += edge_valid.sum()
                detail_error[j] += detail_error_sum(depth, truth, valid)
                values = delta[valid]
                if values.size:
                    counts[j] += values.size
                    totals[j] += values.sum()
                    squares[j] += np.square(values).sum()
                    frame_means[j].append(values.mean())
                    frame_row[j] = values.mean()
                if name in selected:
                    panels.append((depth, np.ma.array(delta, mask=~valid)))
            paired.append(frame_row)
            if name in selected:
                rgb = batch["rgb"][0].permute(1, 2, 0).numpy()
                destination = stage / "predictions" / f"{name}.png"
                destination.parent.mkdir(exist_ok=True)
                mm = np.clip(np.rint(prediction * 1000), 0, 65535).astype(np.uint16)
                if not cv2.imwrite(str(destination), mm):
                    raise OSError(f"Cannot save {destination}")
                native = batch["alignment_reference"][0, 1].numpy()
                comparison(stage / f"{selected[name]:02d}_{name}.png", name, rgb, truth, panels, native, names)

        if not gt_count:
            raise ValueError("The test split has no valid ground-truth pixels")
        denominator = np.where(counts > 0, counts, np.nan)
        means = totals / denominator
        variance = np.maximum(squares / denominator - means**2, 0)
        coverage = counts / gt_count
        paired = np.array(paired)
        win_rates = np.full(n, np.nan)
        for j in range(1, n):
            both = np.isfinite(paired[:, 0]) & np.isfinite(paired[:, j])
            if both.any():
                win_rates[j] = np.mean(paired[both, 0] < paired[both, j])
        w = max(len(m) for m in names) + 2
        lines = ["Full test-set depth benchmark",
                 f"Run {run.name} | {checkpoint.name} | epoch {saved['epoch']} | {lidar_mode}",
                 f"{len(dataset)} frames | {gt_count:,} valid FARO pixels", "",
                 f"{'Method':<{w}} {'Pixel MAE':>10} {'Pixel variance':>16} {'Mean frame MAE':>16} "
                 f"{'Frame variance':>16} {'Coverage':>10} {'Frames':>8} {'Ours better on':>16}"]
        for j, method in enumerate(names):
            samples = frame_means[j]
            mean, var = (np.mean(samples), np.var(samples)) if samples else (np.nan, np.nan)
            wins = "" if j == 0 or not np.isfinite(win_rates[j]) else f"{win_rates[j]:.0%} of frames"
            lines.append(f"{method:<{w}} {means[j]:10.4f} {variance[j]:16.4f} {mean:16.4f} {var:16.4f} "
                         f"{coverage[j]:10.2%} {len(samples):8} {wins:>16}")
        lines.extend(["", "Spatial detail on each method's valid FARO overlap (cm)",
                      f"{'Method':<{w}} {'Boundary MAE':>14} {'Local detail MAE':>18} {'Boundary pixels':>17}"])
        for j, method in enumerate(names):
            boundary_cm = edge_error[j] / edge_count[j] if edge_count[j] else np.nan
            detail_cm = 100 * detail_error[j] / denominator[j]
            lines.append(f"{method:<{w}} {boundary_cm:14.4f} {detail_cm:18.4f} {edge_count[j]:17,d}")
        lines.append("Boundaries use a 3x3 FARO depth range > 10 cm. Local detail removes the valid "
                     "9x9 mean from the signed depth error before taking its absolute value.")
        lines.extend(["", "MAE is in cm. Variances are population variances in cm².",
                      "Pixel statistics pool absolute errors. Frame statistics weight each scored frame equally.",
                      "Coverage is the fraction of valid FARO pixels scored. Baselines require valid input depth.",
                      (f"LiDAR keeps {lidar_points} random points per frame, each on its nearest pixel."
                       if lidar_points is not None else
                       f"LiDAR is averaged into a {lidar_size[0]}x{lidar_size[1]} grid, then bilinearly upsampled."
                       if lidar_size is not None else "LiDAR uses bilinear interpolation."),
                      "Depth Anything V2 uses raw metric depth. Aligned Depth Anything applies the "
                      "model's per-frame scale and shift fit to the same LiDAR.",
                      f"LiDAR + global correction: FARO = {correction[0]:.4f} * LiDAR "
                      f"{100 * correction[1]:+.2f} cm, fit on training frames.",
                      "Locally aligned Depth Anything: per-pixel scale and shift fit between Depth "
                      "Anything and LiDAR, both blurred the same way, applied to sharp Depth Anything."])
        (stage / "test result.txt").write_text("\n".join(lines) + "\n")
        error_chart(stage / "full_test_error_comparison.png", names, frame_means, coverage, len(dataset),
                    win_rates)
        for file in stage.iterdir():
            if file.is_dir():
                (output / file.name).mkdir(exist_ok=True)
                for png in file.iterdir():
                    png.replace(output / file.name / png.name)
            else:
                file.replace(output / file.name)
    print(f"Test results saved in {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Path to the training run's best checkpoint")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    evaluate_on_test(args.checkpoint, args.device)
