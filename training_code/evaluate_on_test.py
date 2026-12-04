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
from training_code.neuralnetwork import load_checkpoint, model_inputs

METHODS = ("Fusion network", "Bilinear LiDAR", "Stereo", "Depth Anything V2")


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


def comparison(path, name, rgb, truth, depths, native_lidar):
    import matplotlib as mpl

    valid_lidar = native_lidar[native_lidar > 0]
    low, high = np.percentile(valid_lidar, [2, 98]) if valid_lidar.size else (0, 10)
    depth_map = mpl.colormaps["viridis"].with_extremes(bad="black")
    error_map = mpl.colormaps["magma"].with_extremes(bad="#aaaaaa")
    fig = Figure(figsize=(16, 12), layout="constrained")
    grid = fig.add_gridspec(4, 12, height_ratios=[1.55, 1, 1, .055])

    def panel(row, col, width, title):
        ax = fig.add_subplot(grid[row, col:col + width])
        ax.set_axis_off()
        ax.set_title(title, fontsize=12)
        return ax

    def show_depth(ax, values):
        return ax.imshow(np.ma.masked_less_equal(values, 0), vmin=low, vmax=max(low + .001, high),
                         cmap=depth_map, interpolation="nearest")

    panel(0, 0, 6, "Main camera").imshow(rgb)
    depth_image = show_depth(panel(0, 6, 6, "FARO ground truth"), truth)
    means = [values.mean() if values.count() else np.inf for _, values in depths]
    supported = np.count_nonzero(truth)
    for j, (depth, errors) in enumerate(depths):
        title = METHODS[j]
        show_depth(panel(1, j * 3, 3, title), depth)
        ax = panel(2, j * 3, 3, title + " vs. FARO")
        error_image = ax.imshow(errors, cmap=error_map, vmin=0, vmax=10, interpolation="nearest")
        mae = means[j]
        winner = np.isfinite(mae) and mae == min(means)
        label = f"MAE {mae:.2f} cm" if np.isfinite(mae) else "MAE n/a"
        label += f"   |   coverage {errors.count() / supported:.0%}" if supported else "   |   coverage n/a"
        ax.text(.02, .03, ("Lowest " if winner else "") + label, transform=ax.transAxes,
                color="black" if winner else "white", fontsize=9, weight="bold" if winner else "normal",
                bbox=dict(facecolor="#ffda56" if winner else "#111111", edgecolor="none", pad=3))
    fig.colorbar(depth_image, cax=fig.add_subplot(grid[3, :6]), orientation="horizontal",
                 extend="both", label="Depth (m)  ·  black = missing depth")
    fig.colorbar(error_image, cax=fig.add_subplot(grid[3, 6:]), orientation="horizontal",
                 extend="max", label="Absolute error (cm)  ·  gray = no comparison")
    fig.suptitle(f"Test frame {name}", fontsize=16)
    fig.savefig(path, dpi=130)


def error_chart(path, means, deviations, coverage, frames):
    fig = Figure(figsize=(8, 5.3))
    ax = fig.subplots()
    fig.subplots_adjust(bottom=.23, top=.89, left=.11, right=.98)

    def bars(axis, labels, values, spread):
        x = np.arange(len(labels))
        axis.bar(x, values, width=.58)
        axis.errorbar(x, values, yerr=[np.zeros_like(spread), spread], fmt="none", ecolor="black", capsize=4)
        axis.set_xticks(x, labels)
        axis.set_ylim(bottom=0)

    bars(ax, METHODS, means, deviations)
    ax.set_ylabel("Mean absolute error (cm)")
    ax.set_title(f"Depth error on {frames} test frames")
    zoom = ax.inset_axes([.09, .46, .38, .45])
    bars(zoom, METHODS[:2], means[:2], deviations[:2])
    zoom.tick_params(labelsize=9)
    zoom.set_title("Closer view (cm)", fontsize=10)
    for i, mean in enumerate(means):
        target = zoom if i < 2 else ax
        if np.isfinite(mean):
            target.text(i, mean * .5, f"{mean:.2f}", color="white", ha="center", va="center", fontsize=9)
    fig.text(.11, .09, "Bars show mean error. Upper whiskers add one standard deviation.", fontsize=9)
    fig.text(.11, .05, "Coverage: " + ", ".join(f"{m} {c:.1%}" for m, c in zip(METHODS, coverage)),
             fontsize=9)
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
    dataset = DepthFusionDataset("test")
    selected = example_names(dataset.names)
    counts = np.zeros(4, dtype=np.int64)
    totals = np.zeros(4)
    squares = np.zeros(4)
    frame_means = [[] for _ in METHODS]
    edge_error = np.zeros(4)
    edge_count = np.zeros(4, dtype=np.int64)
    detail_error = np.zeros(4)
    gt_count = 0
    output = run / "test_result"
    output.mkdir(exist_ok=True)
    print(f"Evaluating {checkpoint.name} on {len(dataset)} test frames", flush=True)
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        for batch in DataLoader(dataset, batch_size=1):
            inputs, reference = model_inputs(batch, device)
            prediction = model(inputs, reference)[0, 0].cpu().numpy()
            edges = boundary_mask(batch["ground_truth"], batch["gt_valid"])
            name = batch["name"][0]
            truth = batch["ground_truth"][0, 0].numpy()
            edge = edges[0, 0].numpy()
            valid_gt = truth > 0
            gt_count += valid_gt.sum()
            depths = (prediction, batch["lidar"][0, 0].numpy(),
                      batch["stereo"][0, 0].numpy(), batch["depth_anything"][0, 0].numpy())
            panels = []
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
                if name in selected:
                    panels.append((depth, np.ma.array(delta, mask=~valid)))
            if name in selected:
                rgb = batch["rgb"][0].permute(1, 2, 0).numpy()
                destination = stage / "predictions" / f"{name}.png"
                destination.parent.mkdir(exist_ok=True)
                mm = np.clip(np.rint(prediction * 1000), 0, 65535).astype(np.uint16)
                if not cv2.imwrite(str(destination), mm):
                    raise OSError(f"Cannot save {destination}")
                native = batch["alignment_reference"][0, 1].numpy()
                comparison(stage / f"{selected[name]:02d}_{name}.png", name, rgb, truth, panels, native)

        if not gt_count:
            raise ValueError("The test split has no valid ground-truth pixels")
        denominator = np.where(counts > 0, counts, np.nan)
        means = totals / denominator
        variance = np.maximum(squares / denominator - means**2, 0)
        coverage = counts / gt_count
        lines = ["Full test-set depth benchmark", f"Run {run.name} | {checkpoint.name} | epoch {saved['epoch']}",
                 f"{len(dataset)} frames | {gt_count:,} valid FARO pixels", "",
                 f"{'Method':<19} {'Pixel MAE':>10} {'Pixel variance':>16} {'Mean frame MAE':>16} "
                 f"{'Frame variance':>16} {'Coverage':>10} {'Frames':>8}"]
        for j, method in enumerate(METHODS):
            samples = frame_means[j]
            mean, var = (np.mean(samples), np.var(samples)) if samples else (np.nan, np.nan)
            lines.append(f"{method:<19} {means[j]:10.4f} {variance[j]:16.4f} {mean:16.4f} {var:16.4f} "
                         f"{coverage[j]:10.2%} {len(samples):8}")
        lines.extend(["", "Spatial detail on each method's valid FARO overlap (cm)",
                      f"{'Method':<19} {'Boundary MAE':>14} {'Local detail MAE':>18} {'Boundary pixels':>17}"])
        for j, method in enumerate(METHODS):
            boundary_cm = edge_error[j] / edge_count[j] if edge_count[j] else np.nan
            detail_cm = 100 * detail_error[j] / denominator[j]
            lines.append(f"{method:<19} {boundary_cm:14.4f} {detail_cm:18.4f} {edge_count[j]:17,d}")
        lines.append("Boundaries use a 3x3 FARO depth range > 10 cm. Local detail removes the valid "
                     "9x9 mean from the signed depth error before taking its absolute value.")
        lines.extend(["", "MAE is in cm. Variances are population variances in cm².",
                      "Pixel statistics pool absolute errors. Frame statistics weight each scored frame equally.",
                      "Coverage is the fraction of valid FARO pixels scored. Baselines require valid input depth.",
                      "LiDAR uses bilinear interpolation. Depth Anything V2 uses raw metric depth."])
        (stage / "test result.txt").write_text("\n".join(lines) + "\n")
        error_chart(stage / "full_test_error_comparison.png", means, np.sqrt(variance), coverage, len(dataset))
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
