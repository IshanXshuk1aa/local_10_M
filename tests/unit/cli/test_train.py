import torch

from ps10m.cli.train import (
    build_parser,
    run_training,
)
from ps10m.data.pipeline import (
    create_token_file,
)


def test_train_parser():
    parser = build_parser()

    args = parser.parse_args(
        [
            "--tokens",
            "tokens.pt",
            "--steps",
            "2",
        ]
    )

    assert args.tokens == "tokens.pt"
    assert args.steps == 2


def test_run_training(tmp_path):
    token_path = tmp_path / "tokens.pt"
    checkpoint_path = (
        tmp_path / "checkpoint.pt"
    )

    tokens = torch.randint(
        0,
        8192,
        (128,),
        dtype=torch.long,
    )

    create_token_file(
        token_path,
        tokens,
    )

    state = run_training(
        config_path="configs/model/ps10m.yaml",
        token_path=token_path,
        checkpoint_path=checkpoint_path,
        steps=2,
        batch_size=2,
        sequence_length=8,
        learning_rate=1e-4,
        device="cpu",
    )

    assert state.step == 2
    assert state.tokens_seen > 0
    assert checkpoint_path.exists()