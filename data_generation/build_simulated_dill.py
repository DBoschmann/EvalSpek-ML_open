from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generation.simulated_raw import build_simulated_collection_from_directory
from data_generation.data import save_dill_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a simulated-spectrum dill payload from a raw directory of .txt files.")
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output-dill", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spectra = build_simulated_collection_from_directory(args.raw_dir)
    save_dill_payload(args.output_dill, spectra)
    print(f"Built {len(spectra)} simulated spectra at {args.output_dill}")


if __name__ == "__main__":
    main()
