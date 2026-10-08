import torch

from ps10m.config import load_model_config
from ps10m.data.pipeline import (
    create_token_file,
    prepare_dataloader,
)
from ps10m.model.architecture import build_architecture
from ps10m.training.engine.trainer import Trainer
from ps10m.training.loss import (
    causal_language_model_loss,
)
from ps10m.training.optimizer import create_optimizer
from ps10m.training.state import TrainingState


CONFIG_PATH = "configs/model/ps10m.yaml"


def test_end_to_end_training(tmp_path):
    config = load_model_config(CONFIG_PATH)

    device = torch.device("cpu")

    # ---------------------------------------------------------
    # Prepare synthetic token data
    # ---------------------------------------------------------

    token_path = tmp_path / "tokens.pt"

    tokens = torch.randint(
        0,
        config.vocab_size,
        (256,),
        dtype=torch.long,
    )

    create_token_file(
        token_path,
        tokens,
    )

    dataloader = prepare_dataloader(
        token_path=token_path,
        sequence_length=16,
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )

    # ---------------------------------------------------------
    # Build model
    # ---------------------------------------------------------

    model = build_architecture(config)

    model.to(device)
    model.train()

    # ---------------------------------------------------------
    # Optimizer
    # ---------------------------------------------------------

    optimizer = create_optimizer(
        model=model,
        learning_rate=1e-4,
    )

    # ---------------------------------------------------------
    # Training state
    # ---------------------------------------------------------

    state = TrainingState()

    # ---------------------------------------------------------
    # Trainer
    # ---------------------------------------------------------

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        state=state,
        device=device,
    )

    # ---------------------------------------------------------
    # Manual training steps
    #
    # Trainer owns model/optimizer/state.
    # Loss computation remains in the training layer.
    # ---------------------------------------------------------

    losses = []

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        trainer.optimizer.zero_grad(
            set_to_none=True
        )

        outputs = trainer.model(
            input_ids=input_ids
        )

        if isinstance(outputs, torch.Tensor):
            logits = outputs

        elif hasattr(outputs, "logits"):
            logits = outputs.logits

        elif isinstance(outputs, dict):
            logits = outputs["logits"]

        else:
            raise TypeError(
                f"Unsupported model output type: "
                f"{type(outputs)}"
            )

        loss = causal_language_model_loss(
            logits=logits,
            labels=labels,
        )

        assert torch.isfinite(loss).item()

        loss.backward()

        trainer.optimizer.step()

        trainer.state.advance(
            tokens=int(labels.numel())
        )

        losses.append(
            float(loss.detach().cpu())
        )

        if trainer.state.step >= 2:
            break

    # ---------------------------------------------------------
    # Verify training occurred
    # ---------------------------------------------------------

    assert trainer.state.step == 2

    assert trainer.state.tokens_seen > 0

    assert len(losses) == 2

    assert all(
        torch.isfinite(
            torch.tensor(loss)
        ).item()
        for loss in losses
    )