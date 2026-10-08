import torch

from ps10m.config import load_model_config
from ps10m.data.pipeline import (
    create_token_file,
    prepare_dataloader,
)
from ps10m.model.architecture import build_architecture
from ps10m.training.checkpoint import (
    load_checkpoint,
    save_checkpoint,
)
from ps10m.training.engine.trainer import Trainer
from ps10m.training.loss import causal_language_model_loss
from ps10m.training.optimizer import create_optimizer
from ps10m.training.state import TrainingState


CONFIG_PATH = "configs/model/ps10m.yaml"


def _training_step(
    trainer: Trainer,
    batch: dict,
) -> float:
    input_ids = batch["input_ids"].to(
        trainer.device
    )

    labels = batch["labels"].to(
        trainer.device
    )

    trainer.model.train()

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

    return float(
        loss.detach().cpu()
    )


def test_training_resume(tmp_path):
    config = load_model_config(
        CONFIG_PATH
    )

    device = torch.device("cpu")

    # ---------------------------------------------------------
    # Prepare data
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

    batch = next(iter(dataloader))

    # ---------------------------------------------------------
    # Original model
    # ---------------------------------------------------------

    model = build_architecture(config)
    model.to(device)
    model.train()

    optimizer = create_optimizer(
        model=model,
        learning_rate=1e-4,
    )

    state = TrainingState()

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        state=state,
        device=device,
    )

    # ---------------------------------------------------------
    # Perform training
    # ---------------------------------------------------------

    first_loss = _training_step(
        trainer,
        batch,
    )

    assert trainer.state.step == 1
    assert trainer.state.tokens_seen > 0

    # ---------------------------------------------------------
    # Save checkpoint
    # ---------------------------------------------------------

    checkpoint_path = (
        tmp_path / "resume.pt"
    )

    save_checkpoint(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=None,
        state=state,
    )

    assert checkpoint_path.exists()

    saved_parameters = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

    saved_step = state.step
    saved_tokens = state.tokens_seen

    # ---------------------------------------------------------
    # Create fresh model
    # ---------------------------------------------------------

    restored_model = build_architecture(
        config
    )

    restored_model.to(device)

    restored_optimizer = create_optimizer(
        model=restored_model,
        learning_rate=1e-4,
    )

    restored_state = TrainingState()

    restored_state = load_checkpoint(
    path=checkpoint_path,
    model=restored_model,
    optimizer=restored_optimizer,
    scheduler=None,
    map_location=device,
)

    restored_trainer = Trainer(
        model=restored_model,
        optimizer=restored_optimizer,
        state=restored_state,
        device=device,
    )

    # ---------------------------------------------------------
    # Verify state restoration
    # ---------------------------------------------------------

    assert restored_state.step == saved_step
    assert restored_state.tokens_seen == saved_tokens

    for name, parameter in (
        restored_model.named_parameters()
    ):
        assert torch.equal(
            parameter,
            saved_parameters[name],
        )

    # ---------------------------------------------------------
    # Continue training
    # ---------------------------------------------------------

    second_loss = _training_step(
        restored_trainer,
        batch,
    )

    assert torch.isfinite(
        torch.tensor(second_loss)
    ).item()

    assert restored_state.step == 2

    assert (
        restored_state.tokens_seen
        > saved_tokens
    )

    assert torch.isfinite(
        torch.tensor(first_loss)
    ).item()