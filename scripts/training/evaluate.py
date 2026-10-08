from __future__ import annotations

import argparse

from ps10m.training.utils.device import get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a PS-10M checkpoint."
    )

    parser.add_argument(
        "--checkpoint",
        required=True,
    )

    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    device = get_device(args.device)

    print(f"checkpoint={args.checkpoint}")
    print(f"device={device}")

    raise RuntimeError(
        "Connect evaluate.py to the existing "
        "PS-10M model configuration and evaluation "
        "dataset before running evaluation."
    )


if __name__ == "__main__":
    main()

