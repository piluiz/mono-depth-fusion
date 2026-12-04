"""Uncertainty-weighted coarse-to-fine fusion on the native camera grid."""
import torch
from torch import nn
import torch.nn.functional as F

INPUT_KEYS = ("rgb", "depth_anything", "lidar", "stereo", "lidar_valid", "stereo_valid")


def load_checkpoint(checkpoint, device):
    """Load a full-frame, aligned DetailFusionNet for evaluation."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (saved.get("model") != DetailFusionNet.__name__
            or not saved.get("native_resolution")
            or saved.get("crop_size") is not None
            or saved.get("model_kwargs", {}).get("fusion_inputs", "aligned") != "aligned"):
        raise ValueError(f"{checkpoint} is not a full-frame, aligned DetailFusionNet checkpoint.")
    model = DetailFusionNet()
    model.load_state_dict(saved["model_state_dict"])
    return model.to(device).eval(), saved


def model_inputs(batch, device):
    """Pack the camera-grid inputs and the native LiDAR alignment reference."""
    async_copy = torch.device(device).type == "cuda"
    inputs = torch.cat([batch[key].to(device, non_blocking=async_copy) for key in INPUT_KEYS], dim=1)
    reference = batch["alignment_reference"].to(device, non_blocking=async_copy)
    return inputs, reference


def fit_metric_alignment(reference):
    """Robust per-frame affine fit using only overlapping positive measurements."""
    mono, lidar = reference.split(1, dim=1)
    valid = (mono > 0) & (lidar > 0) & mono.isfinite() & lidar.isfinite()
    x = torch.where(valid, mono, 0.)
    y = torch.where(valid, lidar, 0.)
    dims = (-2, -1)
    supported = valid.sum(dims, keepdim=True) >= 10
    scale = torch.ones_like(x[..., :1, :1])
    shift = torch.zeros_like(scale)
    # Huber-weighted least squares, with a 5 cm inlier threshold in metric depth.
    for _ in range(4):
        residual = (scale * x + shift - y).abs()
        w = valid * (0.05 / residual.clamp_min(0.05))
        mass = w.sum(dims, keepdim=True).clamp_min(1e-8)
        mx = (w * x).sum(dims, keepdim=True) / mass
        my = (w * y).sum(dims, keepdim=True) / mass
        centered = x - mx
        variance = (w * centered.square()).sum(dims, keepdim=True) / mass
        covariance = (w * centered * (y - my)).sum(dims, keepdim=True) / mass
        slope = covariance / variance.clamp_min(1e-8)
        # Preserve raw metric depth if there is insufficient range for an affine fit.
        use_fit = supported & (variance > 1e-4) & (slope > 0)
        scale = torch.where(use_fit, slope, 1.)
        shift = torch.where(use_fit, my - scale * mx, 0.)
    return scale, shift


def convolution_block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
        nn.GroupNorm(4, outputs),
        nn.SiLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
        nn.GroupNorm(4, outputs),
        nn.SiLU(),
    )


def pooled(values, factor):
    return F.avg_pool2d(values, factor, stride=factor, ceil_mode=True, count_include_pad=False)


def reduced(depth, valid):
    support = pooled(valid.float(), 4)
    mean = pooled(depth * valid, 4) / support.clamp_min(1e-8)
    return mean, support > 0


def expand(values, size):
    return F.interpolate(values, size=size, mode="bilinear", align_corners=False)


def expand_valid(depth, valid, size):
    support = expand(valid.float(), size)
    return expand(depth * valid, size) / support.clamp_min(1e-8)


class FusionLevel(nn.Module):
    """Estimate a separate Laplace error scale for each source in this band."""

    def __init__(self, width, initial_scales):
        super().__init__()
        # RGB, source bands, their validity, and the current metric estimate.
        self.features = convolution_block(10, width)
        self.head = nn.Conv2d(width, 4, 1)
        nn.init.normal_(self.head.weight, std=.01)
        nn.init.zeros_(self.head.bias)
        self.register_buffer("initial_scales", torch.tensor(initial_scales).view(1, 3, 1, 1))

    def forward(self, rgb, bands, valid, anchor):
        inputs = torch.cat((rgb, bands, valid, anchor), dim=1)
        raw_scale, correction = self.head(self.features(inputs)).split((3, 1), dim=1)
        scale = self.initial_scales * F.softplus(raw_scale) + .001  # meters
        precision = valid / scale.square()
        weights = precision / precision.sum(dim=1, keepdim=True).clamp_min(1e-12)
        return (weights * bands).sum(dim=1, keepdim=True), scale, correction


class DetailFusionNet(nn.Module):
    """Predict metric depth at 1/16 scale, then fuse detail bands at 1/4 and full scale."""

    def __init__(self):
        super().__init__()
        self.coarse = FusionLevel(32, [.04, .20, .35])
        self.middle = FusionLevel(24, [.04, .08, .04])
        self.fine = FusionLevel(12, [.02, .04, .02])

    def forward(self, x, alignment_reference, supervision=None):
        """With FARO supervision, also return the auxiliary source-uncertainty loss."""
        rgb, mono, lidar, stereo, lidar_valid, stereo_valid = x.split((3, 1, 1, 1, 1, 1), dim=1)
        scale, shift = fit_metric_alignment(alignment_reference)
        mono = torch.where((mono > 0) & mono.isfinite(), (scale * mono + shift).clamp_min(0), 0.)
        valid = torch.cat((lidar_valid > 0, stereo_valid > 0, mono > 0), dim=1)
        depth = torch.where(valid, torch.cat((lidar, stereo, mono), dim=1), 0.)
        levels = [(depth, valid)]
        colors = [rgb]
        targets = []
        if supervision is not None:
            truth, mask = supervision
            targets.append((truth, mask.bool()))
        for _ in range(2):
            levels.append(reduced(*levels[-1]))
            colors.append(pooled(colors[-1], 4))
            if targets:
                targets.append(reduced(*targets[-1]))

        uncertainty_losses = []
        for i, level in ((2, self.coarse), (1, self.middle), (0, self.fine)):
            depth, valid = levels[i]
            size = depth.shape[-2:]
            if i == 2:
                anchor = torch.zeros_like(depth[:, :1])
                bands = depth
            else:
                anchor = expand(estimate, size)
                # Subtract each sensor's own smooth component. A monocular bias
                # need not be copied into the metric estimate to use its edges.
                bands = torch.where(valid, depth - expand_valid(*levels[i + 1], size), 0.)
            fused, scale, correction = level(colors[i], bands, valid, anchor)
            if i == 2:
                estimate = torch.where(valid.any(1, keepdim=True), fused + .1 * correction,
                                       F.softplus(correction))
            else:
                # RGB can localize an edge within a sensor neighborhood. Bound
                # the refinement by measured detail to avoid copying RGB texture.
                amplitude = F.max_pool2d(bands.abs().amax(1, keepdim=True), 3, stride=1, padding=1)
                estimate = anchor + fused + amplitude * correction.tanh()

            if targets:
                truth, mask = targets[i]
                target_band = truth if i == 2 else truth - expand_valid(*targets[i + 1], size)
                # Train each uncertainty with its own error even if fusion
                # assigns it little weight. Invalid measurements supply no labels.
                supported = valid & mask
                deviation = (bands - target_band).abs().detach()
                nll = deviation / scale + scale.log()
                uncertainty_losses.append((nll * supported).sum() / supported.sum().clamp_min(1))

        prediction = estimate.clamp_min(0)
        if supervision is not None:
            return prediction, torch.stack(uncertainty_losses).mean()
        return prediction
