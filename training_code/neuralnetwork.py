"""Uncertainty-weighted coarse-to-fine fusion on the native camera grid."""
import torch
from torch import nn
import torch.nn.functional as F

INPUT_KEYS = ("rgb", "depth_anything", "lidar", "stereo", "lidar_valid", "stereo_valid")


def load_checkpoint(checkpoint, device):
    """Load a full-frame DetailFusionNet or ScaleFieldNet checkpoint for evaluation."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    models = {cls.__name__: cls for cls in (DetailFusionNet, ScaleFieldNet)}
    if (saved.get("model") not in models
            or not saved.get("native_resolution")
            or saved.get("crop_size") is not None
            or saved.get("model_kwargs", {}).get("fusion_inputs", "aligned") != "aligned"):
        raise ValueError(f"{checkpoint} is not a full-frame DetailFusionNet or ScaleFieldNet checkpoint.")
    cls = models[saved["model"]]
    model = cls(**saved.get("model_kwargs", {})) if cls is ScaleFieldNet else cls()
    model.load_state_dict(saved["model_state_dict"])
    return model.to(device).eval(), saved


def model_inputs(batch, device, keys=INPUT_KEYS):
    """Pack the camera-grid inputs and the native LiDAR alignment reference."""
    async_copy = torch.device(device).type == "cuda"
    inputs = torch.cat([batch[key].to(device, non_blocking=async_copy) for key in keys], dim=1)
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

    input_keys = INPUT_KEYS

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


# ---------------------------------------------------------------------------
# Local alignment and ScaleFieldNet
#
# Diagnostics showed Depth Anything's shape is accurate and its error is mostly a
# scale that drifts across the image. These predict where and how to rescale it.

SCALE_FIELD_KEYS = ("rgb", "depth_anything", "depth_anything_coarse", "lidar", "lidar_valid",
                    "stereo", "stereo_valid")


def box_mean(values, radius):
    """Mean over a (2r+1)^2 window with reflected borders, as two separable passes."""
    k = 2 * radius + 1
    values = F.pad(values, (radius, radius, radius, radius), mode="reflect")
    values = F.avg_pool2d(values, (1, k), stride=1)
    return F.avg_pool2d(values, (k, 1), stride=1)


def local_alignment(mono_coarse, lidar, lidar_valid, radius):
    """Per-pixel scale a and shift b with lidar ~= a * mono_coarse + b in each window.

    mono_coarse is Depth Anything degraded exactly like the LiDAR, so both sides of the
    fit are equally blurry. Apply the result to the sharp Depth Anything.
    """
    w = lidar_valid.float()
    support = box_mean(w, radius)
    n = support.clamp_min(1e-6)
    mx = box_mean(w * mono_coarse, radius) / n
    my = box_mean(w * lidar, radius) / n
    var = box_mean(w * mono_coarse.square(), radius) / n - mx.square()
    cov = box_mean(w * mono_coarse * lidar, radius) / n - mx * my
    a = (cov / (var.clamp_min(0) + 1e-4)).clamp(0, 3)  # 1e-4 m^2 = (1 cm)^2 regularizer
    b = my - a * mx
    supported = support > 0.01
    a = torch.where(supported, a, torch.ones_like(a))
    b = torch.where(supported, b, torch.zeros_like(b))
    # Smooth the coefficients, as in a guided filter, so they vary gently.
    return box_mean(a, radius), box_mean(b, radius)


def downscale_inputs(x, factor):
    """Split ScaleFieldNet inputs and average them to 1/factor resolution."""
    rgb, mono, mono_coarse, lidar, lidar_valid, stereo, stereo_valid = x.split((3, 1, 1, 1, 1, 1, 1), 1)

    def masked(depth, valid):
        support = pooled(valid, factor)
        return pooled(depth * valid, factor) / support.clamp_min(1e-8), (support > 0.5).float()

    lidar_s, lidar_valid_s = masked(lidar, lidar_valid)
    stereo_s, stereo_valid_s = masked(stereo, stereo_valid)
    return (pooled(rgb, factor), pooled(mono, factor), pooled(mono_coarse, factor),
            lidar_s, lidar_valid_s, stereo_s, stereo_valid_s)


def local_aligned_depth(x, factor=4, radius=15):
    """The non-learned baseline: sharp Depth Anything rescaled by the local alignment."""
    mono = x[:, 3:4]
    _, _, mono_coarse_s, lidar_s, lidar_valid_s, _, _ = downscale_inputs(x, factor)
    a, b = local_alignment(mono_coarse_s, lidar_s, lidar_valid_s, radius)
    size = mono.shape[-2:]
    return (expand(a, size) * mono + expand(b, size)).clamp_min(0)


def unet_block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False), nn.GroupNorm(8, outputs), nn.SiLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False), nn.GroupNorm(8, outputs), nn.SiLU())


class ScaleFieldNet(nn.Module):
    """Predict smooth corrections to a local Depth Anything alignment.

    1. Fit a local scale a and shift b of blurred Depth Anything to the LiDAR (no learning).
    2. A U-Net at 1/factor resolution predicts corrections log(da) and db, starting at zero.
    3. Depth = (a*da) * DepthAnything + (b + db), with the fields upsampled and applied to the
       sharp, full-resolution Depth Anything, so its edges pass through unchanged.
    """

    input_keys = SCALE_FIELD_KEYS

    def __init__(self, widths=(32, 64, 128, 256), factor=4, radius=15):
        super().__init__()
        self.factor, self.radius = factor, radius
        # RGB(3), base depth, unexplained LiDAR, LiDAR valid, stereo minus base, stereo valid,
        # and Depth Anything normalized by its frame mean.
        channels = 9
        self.encoders = nn.ModuleList()
        for width in widths:
            self.encoders.append(unet_block(channels, width))
            channels = width
        self.decoders = nn.ModuleList(
            unet_block(widths[i + 1] + widths[i], widths[i]) for i in reversed(range(len(widths) - 1)))
        self.head = nn.Conv2d(widths[0], 2, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, alignment_reference=None, supervision=None):
        mono = x[:, 3:4]
        rgb_s, mono_s, mono_coarse_s, lidar_s, lidar_valid_s, stereo_s, stereo_valid_s = \
            downscale_inputs(x, self.factor)
        a, b = local_alignment(mono_coarse_s, lidar_s, lidar_valid_s, self.radius)
        base_s = a * mono_s + b
        # Give the network errors relative to the baseline rather than absolute depth.
        unexplained = (lidar_s - (a * mono_coarse_s + b)) * lidar_valid_s
        stereo_gap = ((stereo_s - base_s) * stereo_valid_s).clamp(-1, 1)
        relative = mono_s / mono_s.mean((-2, -1), keepdim=True).clamp_min(1e-3)
        features = torch.cat((rgb_s, base_s, unexplained, lidar_valid_s, stereo_gap,
                              stereo_valid_s, relative), 1)

        skips = []
        for i, encoder in enumerate(self.encoders):
            features = encoder(features if i == 0 else F.max_pool2d(features, 2, ceil_mode=True))
            skips.append(features)
        for decoder, skip in zip(self.decoders, reversed(skips[:-1])):
            features = decoder(torch.cat((expand(features, skip.shape[-2:]), skip), 1))
        log_scale, shift = self.head(features).split(1, 1)

        size = mono.shape[-2:]
        scale_field = expand(a * log_scale.clamp(-1, 1).exp(), size)
        shift_field = expand(b + shift, size)
        prediction = (scale_field * mono + shift_field).clamp_min(0)
        if supervision is not None:
            return prediction, prediction.new_zeros(())
        return prediction
