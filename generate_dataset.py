"""Generate and save a toy dataset for the prototype.

Usage:
    python generate_dataset.py --output data/toy_dataset.pt --seed 7
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from data.toy_data import build_toy_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate toy dataset for influence maximization prototype")
    parser.add_argument("--output", type=str, default="data/toy_dataset.pt", help="output .pt file path")
    parser.add_argument("--seed", type=int, default=7, help="random seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = build_toy_data(seed=args.seed)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dataset, output_path)

    print("Saved toy dataset:")
    print(f"  path: {output_path}")
    print(f"  num_users: {dataset['num_users']}")
    print(f"  history_text shape: {tuple(dataset['user_history_text'].shape)}")
    print(f"  edge snapshots: {len(dataset['edge_index_seq'])}")


if __name__ == "__main__":
    main()
