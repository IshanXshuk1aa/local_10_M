from __future__ import annotations

import argparse

from ps10m.training.utils.device import get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resume PS-10M training."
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

    parser.add_argument(
        "--steps",
        type=int,
        default=100,
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    device = get_device(args.device)

    print(f"checkpoint={args.checkpoint}")
    print(f"device={device}")
    print(f"additional_steps={args.steps}")

    raise RuntimeError(
        "Connect resume.py to the existing "
        "PS-10M model configuration before "
        "resuming training."
    )


if __name__ == "__main__":
    main()

