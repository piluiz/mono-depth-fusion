#!/usr/bin/env python3
"""Assign whole ARKitScenes visits to train/val/test and write splits/<name>.txt.

All videos from a visit stay together. Each file lists one video ID per line. Rerunning with the
same seed and data reproduces the same split.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]


def collect_visits(raw):
    counts = Counter()
    video_visits = {}
    for path in raw.glob("*/sample.json"):
        sample = json.loads(path.read_text())
        video, visit = sample.get("video_id"), sample.get("visit_id")
        if video is None or visit is None or not str(video).strip() or not str(visit).strip():
            raise ValueError(f"Missing video_id or visit_id in {path}")
        video, visit = str(video), str(visit)
        if video_visits.setdefault(video, visit) != visit:
            raise ValueError(f"Video {video} has conflicting visit IDs in {raw}")
        counts[visit] += 1
    return counts, video_visits


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--output", type=Path, default=ROOT / "splits")
    parser.add_argument("--val", type=float, default=0.15, help="Target fraction of samples")
    parser.add_argument("--test", type=float, default=0.15, help="Target fraction of samples")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if not (0 <= args.val < 1 and 0 <= args.test < 1 and args.val + args.test < 1):
        parser.error("Validation and test fractions must be nonnegative and sum to less than 1")
    counts, video_visits = collect_visits(args.raw)
    fractions = {"test": args.test, "val": args.val, "train": 1 - args.val - args.test}
    active = [name for name, fraction in fractions.items() if fraction > 0]
    if len(counts) < len(active):
        parser.error(f"Need at least {len(active)} distinct visits, found {len(counts)}")

    remaining = sorted(counts)
    random.Random(args.seed).shuffle(remaining)
    total = sum(counts.values())
    assignment = {}
    for index, name in enumerate(active[:-1]):
        target = fractions[name] * total
        samples = 0
        # Reserve a visit for every later split. Keep the seeded order, then
        # choose a closer-sized visit when the next one would overshoot.
        reserve = len(active) - index - 1
        while len(remaining) > reserve and samples < target:
            visit = remaining[-1]
            if samples + counts[visit] > target:
                visit = min(remaining, key=lambda v: abs(target - samples - counts[v]))
                if samples and abs(target - samples - counts[visit]) >= target - samples:
                    break
            remaining.remove(visit)
            assignment[visit] = name
            samples += counts[visit]
    assignment.update((visit, "train") for visit in remaining)

    args.output.mkdir(parents=True, exist_ok=True)
    for name in fractions:
        visits = {v for v, split in assignment.items() if split == name}
        videos = sorted(video for video, visit in video_visits.items() if visit in visits)
        (args.output / f"{name}.txt").write_text("".join(f"{v}\n" for v in videos))
        samples = sum(counts[v] for v in visits)
        print(f"{name:<6}{len(visits):>3} visits {len(videos):>4} videos "
              f"{samples:>5} samples ({samples / total:.1%})")


if __name__ == "__main__":
    main()
