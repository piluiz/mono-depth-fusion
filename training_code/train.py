"""Train the metric depth fusion model with python training_code/train.py."""

EPOCHS = 2
BATCH_SIZE = 2
TRAIN_WORKERS = 6
GRADIENT_WEIGHT = 0.5
DETAIL_WEIGHT = 10.0  # Weight on local-detail MAE after removing the 9x9 mean depth error.
VAL_WORKERS = 4
LEARNING_RATE = 2e-4
LR_PATIENCE = 2
LR_FACTOR = 0.5
UNCERTAINTY_WEIGHT = 0.01  # meters per unit of source Laplace NLL
BOUNDARY_WEIGHT = 1.0
DEVICE = "auto"

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
import signal
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training_code.neuralnetwork import DetailFusionNet, INPUT_KEYS, model_inputs


def read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


def load_meters(path):
    """Read a millimeter depth PNG as float meters, with zero for missing depth."""
    return read_image(path).astype(np.float32) / 1000


def upsample(depth, shape):
    """Bilinearly resize depth, keeping only pixels whose neighbors were all valid."""
    size = (shape[1], shape[0])
    valid = (depth > 0).astype(np.float32)
    resized = cv2.resize(depth, size, interpolation=cv2.INTER_LINEAR)
    support = cv2.resize(valid, size, interpolation=cv2.INTER_LINEAR)
    return np.where(support > 0.999, resized, 0)


def downsample_for_alignment(mono, lidar_shape):
    """Average valid monocular depths over each native LiDAR footprint."""
    size = lidar_shape[::-1]
    valid = (mono > 0).astype(np.float32)
    total = cv2.resize(mono * valid, size, interpolation=cv2.INTER_AREA)
    support = cv2.resize(valid, size, interpolation=cv2.INTER_AREA)
    return np.where(support > 0.5, total / np.maximum(support, 1e-6), 0)


class DepthFusionDataset(Dataset):
    """Full camera frames from the videos assigned to one split. Depths are in meters."""

    def __init__(self, split, augment=False, data=ROOT / "data", splits=ROOT / "splits"):
        data = Path(data)
        videos = set((Path(splits) / f"{split}.txt").read_text().split())
        self.processed = data / "processed_data"
        self.augment = augment
        self.names = []
        for notes in sorted((self.processed / "annotations").glob("*")):
            images = self.processed / "images" / notes.name
            if (notes / "ground_truth.png").is_file() and (images / "depthanything_depth.png").is_file():
                meta = json.loads((data / "raw" / notes.name / "sample.json").read_text())
                if meta["video_id"] in videos:
                    self.names.append(notes.name)
        if not self.names:
            raise ValueError(f"No processed samples for split {split!r}")

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        images = self.processed / "images" / name
        notes = self.processed / "annotations" / name
        return self.load_frame(images, notes, self.augment)

    @staticmethod
    def load_frame(images, notes, augment=False):
        """Load one full camera frame and its native LiDAR alignment reference."""
        rgb = read_image(notes / "main.png")
        shape = rgb.shape[:2]

        def camera_depth(path):
            depth = load_meters(path)
            if depth.shape != shape:
                raise ValueError(f"{path} does not match camera grid {shape}")
            return depth

        lidar = load_meters(images / "lidar.png")
        mono = camera_depth(images / "depthanything_depth.png")
        sample = {
            "rgb": rgb[..., ::-1].astype(np.float32) / 255,
            "lidar": upsample(lidar, shape),
            "depth_anything": mono,
            "stereo": camera_depth(images / "stereo_depth.png"),
            "ground_truth": camera_depth(notes / "ground_truth.png"),
        }
        if augment and np.random.default_rng().random() < 0.5:
            sample = {key: value[:, ::-1] for key, value in sample.items()}

        result = {"name": images.name}
        for key, value in sample.items():
            array = np.ascontiguousarray(value)
            result[key] = torch.from_numpy(array.transpose(2, 0, 1) if key == "rgb" else array[None])
        for key, mask in (("lidar", "lidar_valid"), ("stereo", "stereo_valid"), ("ground_truth", "gt_valid")):
            result[mask] = (result[key] > 0).float()
        # The per-frame alignment pairs stay on the original LiDAR grid.
        reference = np.stack((downsample_for_alignment(mono, lidar.shape), lidar))
        result["alignment_reference"] = torch.from_numpy(reference)
        return result


def init_loader_worker(worker_id):
    # The parent handles Ctrl+C and releases the workers before test evaluation.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # Parallelize across samples instead of starting an OpenCV pool per worker.
    cv2.setNumThreads(1)


def select_device(requested):
    available = {"mps": torch.backends.mps.is_available, "cuda": torch.cuda.is_available}
    if requested == "auto":
        for name, is_available in available.items():
            if is_available():
                return torch.device(name)
        return torch.device("cpu")
    if requested in available and not available[requested]():
        raise ValueError(f"Requested device {requested} is unavailable. Use --device auto for fallback.")
    return torch.device(requested)


def gradient_mae(residual, valid):
    """MAE of horizontal and vertical gradient differences over valid endpoint pairs."""
    horizontal = valid[..., 1:] * valid[..., :-1]
    vertical = valid[..., 1:, :] * valid[..., :-1, :]
    error = (residual.diff(dim=-1).abs() * horizontal).sum()
    error += (residual.diff(dim=-2).abs() * vertical).sum()
    return error / (horizontal.sum() + vertical.sum()).clamp_min(1)


def boundary_mask(depth, valid):
    """Valid FARO pixels with more than 10 cm depth range in a 3x3 neighborhood."""
    valid = valid.bool()
    high = F.max_pool2d(depth.masked_fill(~valid, float("-inf")), 3, stride=1, padding=1)
    low = -F.max_pool2d((-depth).masked_fill(~valid, float("-inf")), 3, stride=1, padding=1)
    return valid & ((high - low) > 0.1)


def local_detail_error(residual, valid):
    """Sum absolute errors after removing the valid-pixel 9x9 mean signed error."""
    def box_mean(values):
        # Separable box filter over roughly one native LiDAR sampling interval.
        horizontal = F.avg_pool2d(values, (1, 9), stride=1, padding=(0, 4))
        return F.avg_pool2d(horizontal, (9, 1), stride=1, padding=(4, 0))

    support = box_mean(valid.float())
    local_mean = box_mean(residual * valid) / support.clamp_min(1e-8)
    return ((residual - local_mean).abs() * valid).sum()


def train_epoch(model, loader, device, optimizer, gradient_weight, detail_weight=DETAIL_WEIGHT):
    """Update model weights and report MAE pooled across valid FARO pixels."""
    model.train()
    errors = []
    valid_pixels = 0
    for batch in loader:
        count = int(batch["gt_valid"].sum().item())
        if not count:
            continue
        inputs, reference = model_inputs(batch, device)
        target = batch["ground_truth"].to(device, non_blocking=True)
        valid = batch["gt_valid"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        prediction, uncertainty_loss = model(inputs, reference, supervision=(target, valid))
        residual = prediction - target
        absolute = residual.abs()
        error = (absolute * valid).sum()
        edges = boundary_mask(target, valid)
        edge_mae = (absolute * edges).sum() / edges.sum().clamp_min(1)
        loss = error / count + UNCERTAINTY_WEIGHT * uncertainty_loss + BOUNDARY_WEIGHT * edge_mae
        if gradient_weight:
            loss = loss + gradient_weight * gradient_mae(residual, valid)
        if detail_weight:
            detail_mae = local_detail_error(residual, valid) / count
            loss = loss + detail_weight * detail_mae
        loss.backward()
        optimizer.step()
        errors.append(error.detach())
        valid_pixels += count

    if not valid_pixels:
        raise ValueError("Training split contains no valid ground-truth pixels")
    return sum(torch.stack(errors).tolist()) / valid_pixels


@torch.inference_mode()
def validate(model, loader, device):
    """Return global, boundary and local-detail MAE on all validation frames."""
    model.eval()
    errors, boundary_errors, detail_errors, boundary_counts = [], [], [], []
    valid_pixels = 0
    for batch in loader:
        inputs, reference = model_inputs(batch, device)
        target = batch["ground_truth"].to(device, non_blocking=True)
        valid = batch["gt_valid"].to(device, non_blocking=True)
        residual = model(inputs, reference) - target
        absolute = residual.abs()
        edges = boundary_mask(target, valid)
        errors.append((absolute * valid).sum())
        boundary_errors.append((absolute * edges).sum())
        detail_errors.append(local_detail_error(residual, valid))
        boundary_counts.append(edges.sum())
        valid_pixels += int(batch["gt_valid"].sum().item())

    if not valid_pixels:
        raise ValueError("Validation split contains no valid ground-truth pixels")
    boundary_pixels = sum(torch.stack(boundary_counts).tolist())
    boundary_mae = sum(torch.stack(boundary_errors).tolist()) / boundary_pixels if boundary_pixels else math.nan
    return (sum(torch.stack(errors).tolist()) / valid_pixels, boundary_mae,
            sum(torch.stack(detail_errors).tolist()) / valid_pixels)


def create_run_folder(parent):
    """Reserve a folder named for the local start time of this run."""
    parent.mkdir(parents=True, exist_ok=True)
    while True:
        started = datetime.now().astimezone()
        folder = parent / started.strftime("%Y-%m-%d_%H-%M-%S.%f%z")
        try:
            folder.mkdir()
        except FileExistsError:
            continue
        return folder


def save_loss_curve(run_dir, train_losses, val_losses):
    """Refresh the run's loss plot after each completed epoch."""
    epochs = range(1, len(train_losses) + 1)
    figure = Figure(figsize=(7, 4), layout="constrained")
    ax = figure.subplots()
    marker = "o" if len(train_losses) == 1 else None
    ax.plot(epochs, train_losses, marker=marker, label="Training")
    ax.plot(epochs, val_losses, marker=marker, label="Validation")
    ax.set(xlabel="Epoch", ylabel="Masked mean absolute error (m)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if len(train_losses) == 1:
        ax.set_xticks([1])
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    pending = run_dir / "loss_curve.png.tmp"
    figure.savefig(pending, format="png", dpi=140)
    pending.replace(run_dir / "loss_curve.png")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                        help="Full frames per training batch (default: %(default)s)")
    parser.add_argument("--num-workers", type=int, default=TRAIN_WORKERS,
                        help="Training data-loading workers (default: %(default)s, use 0 for serial loading)")
    parser.add_argument("--val-workers", type=int,
                        help=f"Validation data-loading workers (defaults to --num-workers capped at {VAL_WORKERS})")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--gradient-weight", type=float, default=GRADIENT_WEIGHT,
                        help="Weight on masked depth-gradient MAE (0 disables it)")
    parser.add_argument("--detail-weight", type=float, default=DETAIL_WEIGHT,
                        help="Weight on masked 9x9 local-detail MAE (default: %(default)s, 0 disables it)")
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default=DEVICE,
                        help="auto selects MPS, then CUDA, then CPU.")
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "result" / "best_unet.pt",
                        help="Parent directory and filename; a timestamped run folder is inserted between them.")
    args = parser.parse_args()
    if not math.isfinite(args.gradient_weight) or args.gradient_weight < 0:
        parser.error("--gradient-weight must be finite and nonnegative")
    if not math.isfinite(args.detail_weight) or args.detail_weight < 0:
        parser.error("--detail-weight must be finite and nonnegative")
    if args.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    if args.val_workers is None:
        args.val_workers = min(VAL_WORKERS, args.num_workers)
    if args.val_workers < 0:
        parser.error("--val-workers must be nonnegative")
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("epochs, batch size, and learning rate must be positive")
    if args.checkpoint.name.casefold() in ("", "..", "params.yaml", "validation.csv", "loss_curve.png", "loss_curve.png.tmp"):
        parser.error("--checkpoint requires a model filename distinct from the run configuration and loss plot")

    return args


def main():
    args = parse_args()
    device = select_device(args.device)
    train_data = DepthFusionDataset("train", augment=True)
    val_data = DepthFusionDataset("val")
    # A multi-frame batch is hundreds of MiB. Keep one queued batch per worker.
    train_prefetch = None
    if args.num_workers and args.batch_size > 1:
        train_prefetch = 1
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=device.type == "cuda",
                              prefetch_factor=train_prefetch,
                              persistent_workers=args.num_workers > 0, worker_init_fn=init_loader_worker)
    # Each validation worker prefetches one native frame.
    val_loader = DataLoader(val_data, batch_size=1, num_workers=args.val_workers,
                            prefetch_factor=1 if args.val_workers else None, pin_memory=device.type == "cuda",
                            persistent_workers=args.val_workers > 0, worker_init_fn=init_loader_worker)
    model = DetailFusionNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=LR_FACTOR, patience=LR_PATIENCE, threshold=0.0)
    run_dir = create_run_folder(args.checkpoint.parent)
    checkpoint = run_dir / args.checkpoint.name
    params = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "val_workers": args.val_workers,
        "learning_rate": args.lr,
        "lr_scheduler": type(scheduler).__name__,
        "lr_factor": LR_FACTOR,
        "lr_patience": LR_PATIENCE,
        "device": str(device),
        "model": type(model).__name__,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "optimizer": type(optimizer).__name__,
        "loss": "masked_mae_with_detail_and_source_uncertainty",
        "uncertainty_weight": UNCERTAINTY_WEIGHT,
        "boundary_weight": BOUNDARY_WEIGHT,
        "gradient_weight": args.gradient_weight,
        "detail_weight": args.detail_weight,
        "selection_metric": "val_mae_m",
        "input_keys": list(INPUT_KEYS),
        "native_resolution": True,
        "train_samples": len(train_data),
        "val_samples": len(val_data),
        "checkpoint": checkpoint.name,
    }
    with (run_dir / "params.yaml").open("w", encoding="utf-8") as config:
        yaml.safe_dump(params, config, sort_keys=False)
    print(f"Run folder: {run_dir}", flush=True)
    print(f"Training on {device} with {len(train_data)} training and "
          f"{len(val_data)} validation samples", flush=True)

    train_losses = []
    val_losses = []
    best_val = float("inf")
    best_epoch = 0
    history = run_dir / "validation.csv"
    history.write_text("epoch,train_mae_m,val_mae_m,val_boundary_mae_m,val_detail_mae_m\n")
    try:
        with tqdm(total=args.epochs, desc="Training", unit="epoch", dynamic_ncols=True) as progress:
            for epoch in range(1, args.epochs + 1):
                epoch_lr = optimizer.param_groups[0]["lr"]
                train_mae = train_epoch(model, train_loader, device, optimizer, args.gradient_weight, args.detail_weight)
                val_mae, edge_mae, detail_mae = validate(model, val_loader, device)
                with history.open("a") as log:
                    log.write(f"{epoch},{train_mae},{val_mae},{edge_mae},{detail_mae}\n")
                scheduler.step(val_mae)
                if val_mae < best_val:
                    best_val = val_mae
                    best_epoch = epoch
                    pending = checkpoint.with_name(checkpoint.name + ".tmp")
                    torch.save({"model": type(model).__name__,
                                "model_state_dict": model.state_dict(), "epoch": epoch,
                                "native_resolution": True,
                                "val_mae_m": val_mae, "val_boundary_mae_m": edge_mae,
                                "val_detail_mae_m": detail_mae, "input_keys": INPUT_KEYS}, pending)
                    pending.replace(checkpoint)
                    progress.write(f"Saved {checkpoint}")
                train_losses.append(train_mae)
                val_losses.append(val_mae)
                save_loss_curve(run_dir, train_losses, val_losses)
                progress.set_postfix_str(
                    f"train MAE {train_mae:.5f} m, val MAE {val_mae:.5f} m, boundary {edge_mae:.4f} m, lr {epoch_lr:.1e}", refresh=False)
                progress.update(1)
    except KeyboardInterrupt:
        if not checkpoint.is_file():
            print("Training interrupted before the first best checkpoint was saved. Skipping test evaluation.",
                  flush=True)
            return
        print("Training interrupted. Evaluating the best saved checkpoint.", flush=True)
    else:
        if not best_epoch:
            return
        print(f"Best validation MAE {best_val:.5f} m at epoch {best_epoch}: {checkpoint}", flush=True)
    del train_loader, val_loader, scheduler, optimizer, model
    from training_code.evaluate_on_test import evaluate_on_test

    evaluate_on_test(checkpoint, device)


if __name__ == "__main__":
    main()
