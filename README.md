# Multi-Sensor and Monocular Depth Fusion for Accurate Depth Estimation

Each depth source has its own weak spot. Low-cost LiDAR is low-resolution, stereo depth has holes and noise, and monocular depth can have a distance bias even when it captures a sharp edge. This project fuses a frozen metric Depth Anything V2 prediction with LiDAR, stereo depth and RGB guidance. The network learns how much to trust each depth source at coarse and fine scales. Training and evaluation use [ARKitScenes](https://rerun.io/examples/spatial-computing/arkit_scenes), with high-resolution FARO laser-scan depth as ground truth. We compare against the raw sensor depth, a scale-aligned Depth Anything baseline, and Prior Depth Anything. Our goal is a model that is more accurate than both the raw sensor depth and the scale-aligned baseline, and ideally one that matches Prior Depth Anything on standard benchmarks while being more robust to realistic sensor errors like misalignment and edge noise.

## ARKitScenes data preparation

Run these commands to download 1,000 samples into `data/raw` and process them into `data/processed_data`.

```bash
python3 -m pip install -r requirements.txt
python3 scripts/download_data.py --count 1000
python3 scripts/process_data.py
```

## Train/val/test split

`scripts/make_split.py` assigns whole visits to train, val, or test (about 70/15/15 by sample count). All videos and frames from a given visit stay together. It writes one video ID per line to `splits/train.txt`, `splits/val.txt`, and `splits/test.txt`. Run the command below after downloading the data to generate the split files locally. The same data and seed reproduce the same split.

```bash
python3 scripts/make_split.py
```

## Baselines

`scripts/evaluate_baselines.py` scores each depth source against the FARO ground truth: upsampled LiDAR, stereo, raw Depth Anything, and Depth Anything aligned to the LiDAR with a per-image scale (and scale + shift). It prints AbsRel, RMSE, δ<1.25, and coverage (the share of ground-truth pixels a method fills), averaged over samples.

```bash
python3 scripts/evaluate_baselines.py --split test            # test videos only
python3 scripts/evaluate_baselines.py --csv results.csv       # also save per-sample metrics
python3 scripts/evaluate_baselines.py --split test --checkpoint "result/<run>/best_unet.pt"  # add DetailFusionNet as the "fusion" row
```

## Full-resolution fusion training

```bash
python3 training_code/train.py
```

Each run saves its checkpoint, training history, and test results in `result/<run>/` at the repository root. Replace `<run>` in the evaluation commands with the timestamped folder printed by training.

Training uses full camera frames, two at a time. The dataset in `training_code/train.py` loads RGB, Depth Anything, stereo and FARO on the camera grid and bilinearly upsamples the low-resolution LiDAR. Training applies random horizontal flips. Validation scores one full frame at a time with up to four loader workers. Use `--batch-size`, `--num-workers` and `--val-workers` to adjust these settings.

- `training_code/neuralnetwork.py` defines DetailFusionNet. It aligns monocular depth to native LiDAR measurements, estimates metric depth at 1/16 scale, and adds detail at 1/4 and full resolution. Each stage learns how much to trust each depth source.
- `training_code/train.py` trains with masked MAE, gradient MAE, boundary MAE, local-detail MAE and source uncertainty. The local-detail term compares predicted and FARO depth variations within a 9×9 window. Its default weight is 10.0 and can be set with `--detail-weight`. It records overall, boundary and local-detail validation MAE in meters in `validation.csv`. The lowest overall validation MAE selects `best_unet.pt`.
- `training_code/evaluate_on_test.py` evaluates that checkpoint after training or after Ctrl+C once a checkpoint exists. It writes test metrics, the comparison chart, ten example visualizations and full-resolution prediction PNGs under the run's `test_result/` folder.

### Degraded LiDAR and ScaleFieldNet

The full ARKit LiDAR is already accurate, so we also simulate a cheaper sensor:

```bash
python3 training_code/train.py --lidar-size 16 12                      # coarse 16x12 LiDAR, upsampled
python3 training_code/train.py --lidar-points 576                      # 576 random single points
python3 training_code/train.py --model scalefield --lidar-size 16 12   # ScaleFieldNet
```

- `--model scalefield` selects ScaleFieldNet (`training_code/neuralnetwork.py`). It fits a local scale and shift between Depth Anything and the LiDAR (both blurred the same way), then a U-Net at 1/4 resolution learns corrections to that scale and shift. The final depth is the corrected scale times the sharp, full-resolution Depth Anything plus the corrected shift, so the network starts at the local-alignment baseline and Depth Anything's edges pass through.
- `evaluate_on_test.py` also scores two non-learned baselines: LiDAR with one global scale and offset fit on the training split (the ARKit LiDAR reads slightly short), and locally aligned Depth Anything. The chart's right panel compares ours with the strongest baselines and reports how often ours wins per frame.
- `scripts/diagnose_edges.py` checks how much Depth Anything could help: an oracle that rescales it locally to the ground truth reaches about 0.5–0.8 cm.

To evaluate an existing full-frame, aligned DetailFusionNet checkpoint directly:

```bash
python3 training_code/evaluate_on_test.py "result/<run>/best_unet.pt"
```
