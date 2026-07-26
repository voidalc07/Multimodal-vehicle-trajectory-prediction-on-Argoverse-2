#!/usr/bin/env python3
"""Benchmark packed-memmap DataLoader throughput without running a model."""

from __future__ import annotations

import argparse
import math
import os
import resource
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from train import PackedMemmapDataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="train", choices=("train", "val"))
    parser.add_argument("--data-root", type=Path, default=Path("data/proc"))
    parser.add_argument("--batches", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu", help="Accepted for script consistency; no model runs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batches <= 0 or args.batch_size <= 0:
        raise ValueError("--batches and --batch-size must be positive")
    dataset = PackedMemmapDataset(args.data_root / args.split)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    dataset.reset_timing()
    before = resource.getrusage(resource.RUSAGE_SELF)
    iterator = iter(loader)
    started = time.perf_counter()
    for _ in range(args.batches):
        try:
            next(iterator)
        except StopIteration:
            iterator = iter(loader)
            next(iterator)
    elapsed = time.perf_counter() - started
    after = resource.getrusage(resource.RUSAGE_SELF)

    batches_per_second = args.batches / elapsed
    seconds_per_batch = elapsed / args.batches
    projected_minutes = seconds_per_batch * math.ceil(20_000 / args.batch_size) / 60.0
    collate_seconds = max(0.0, elapsed - dataset.getitem_seconds)
    print(f"batches/sec              : {batches_per_second:.2f}")
    print(f"projected min/epoch @20k : {projected_minutes:.2f}")
    print(f"getitem + memmap/cast    : {dataset.getitem_seconds:.3f} s ({dataset.getitem_seconds / elapsed:.1%})")
    print(f"fp16->fp32 sample copies : {dataset.cast_seconds:.3f} s ({dataset.cast_seconds / elapsed:.1%})")
    print(f"collate/iterator overhead: {collate_seconds:.3f} s ({collate_seconds / elapsed:.1%})")
    print(
        "page faults (minor/major): "
        f"{after.ru_minflt - before.ru_minflt}/{after.ru_majflt - before.ru_majflt}"
    )
    if projected_minutes > 6.0:
        print("projection exceeds 6 min/epoch; inspect the largest timing component and page-fault count above.")


if __name__ == "__main__":
    main()
