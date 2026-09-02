from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def generate_rows(*, samples: int, channels: int, seed: int) -> tuple[list[str], list[list[object]]]:
    if samples < 8:
        raise ValueError("At least eight samples are required for the reference split.")
    if channels < 16:
        raise ValueError("At least sixteen channels are required.")
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, channels, dtype=np.float32)
    rows: list[list[object]] = []
    for index in range(samples):
        fraction_a = 0.1 + 0.8 * index / (samples - 1)
        fraction_b = 1.0 - fraction_a
        peak_a = np.exp(-0.5 * ((x - 0.30) / 0.055) ** 2)
        peak_b = np.exp(-0.5 * ((x - 0.72) / 0.075) ** 2)
        background = 0.04 + 0.02 * x
        counts = 5000.0 * (fraction_a * peak_a + fraction_b * peak_b + background)
        counts += rng.normal(0.0, 2.0, size=channels)
        counts = np.clip(counts, 0.0, None)
        rows.append(
            [
                f"synthetic-{index:03d}",
                round(float(fraction_a), 8),
                round(float(fraction_b), 8),
                *[round(float(value), 6) for value in counts],
            ]
        )
    header = ["sample_id", "target::component_a", "target::component_b"]
    header.extend(f"channel::{index:04d}" for index in range(channels))
    return header, rows


def write_example(path: Path, *, samples: int, channels: int, seed: int, overwrite: bool = False) -> Path:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing example data: {path}")
    header, rows = generate_rows(samples=samples, channels=channels, seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the public, synthetic PGAA-like smoke-test spectra.")
    parser.add_argument("--output", type=Path, default=Path("examples/data/synthetic_spectra.csv"))
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(write_example(args.output, samples=args.samples, channels=args.channels, seed=args.seed, overwrite=args.overwrite))
