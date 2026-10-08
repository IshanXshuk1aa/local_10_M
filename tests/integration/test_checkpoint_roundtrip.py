from __future__ import annotations

import torch


def test_checkpoint_roundtrip(tmp_path):
    """
    Verify that a checkpoint restores:

    - model parameters
    - optimizer state
    - training state
    """

    from ps10m.config import load_model_config
    from ps10m.model.architecture import build_architecture
    from ps10m.training.checkpoint import (
        load_checkpoint,
        save_checkpoint,
    )
    from ps10m.training.loss import causal_language_model_loss
    from ps10m.training.optimizer import create_optimizer
    from ps10m.training.state import TrainingState

    config = load_model_config(
        "configs/model/ps10m.yaml"
    )

    device = torch.device("cpu")

    # ---------------------------------------------------------
    # Create original model
    # ---------------------------------------------------------

    model = build_architecture(config)
    model.to(device)
    model.train()

    optimizer = create_optimizer(
        model=model,
        learning_rate=1e-4,
    )

    state = TrainingState()

    input_ids = torch.randint(
        0,
        config.vocab_size,
        (1, 16),
        dtype=torch.long,
        device=device,
    )

    labels = input_ids.clone()

    # ---------------------------------------------------------
    # Perform one training step
    # ---------------------------------------------------------

    optimizer.zero_grad(set_to_none=True)

    outputs = model(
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
            f"Unsupported model output type: {type(outputs)}"
        )

    loss = causal_language_model_loss(
        logits=logits,
        labels=labels,
    )

    assert torch.isfinite(loss).item()

    loss.backward()
    optimizer.step()

    # Record that training actually occurred.
    state.advance(
        tokens=int(labels.numel())
    )

    # ---------------------------------------------------------
    # Save checkpoint
    # ---------------------------------------------------------

    checkpoint_path = (
        tmp_path / "checkpoint.pt"
    )

    save_checkpoint(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=None,
        state=state,
    )

    assert checkpoint_path.exists()

    # ---------------------------------------------------------
    # Create fresh model and optimizer
    # ---------------------------------------------------------

    restored_model = build_architecture(config)
    restored_model.to(device)

    restored_optimizer = create_optimizer(
        model=restored_model,
        learning_rate=1e-4,
    )

    restored_state = TrainingState()

    # ---------------------------------------------------------
    # Restore checkpoint
    # ---------------------------------------------------------

    restored_state = load_checkpoint(
    path=checkpoint_path,
    model=restored_model,
    optimizer=restored_optimizer,
    scheduler=None,
    map_location=device,
)

    # ---------------------------------------------------------
    # Compare model parameters
    # ---------------------------------------------------------

    original_parameters = dict(
        model.named_parameters()
    )

    restored_parameters = dict(
        restored_model.named_parameters()
    )

    assert (
        original_parameters.keys()
        == restored_parameters.keys()
    )

    for name in original_parameters:
        assert torch.equal(
            original_parameters[name],
            restored_parameters[name],
        ), f"Parameter mismatch: {name}"

    # ---------------------------------------------------------
    # Compare optimizer state
    # ---------------------------------------------------------

    original_optimizer_state = (
        optimizer.state_dict()["state"]
    )

    restored_optimizer_state = (
        restored_optimizer.state_dict()["state"]
    )

    assert (
        original_optimizer_state.keys()
        == restored_optimizer_state.keys()
    )

    for key in original_optimizer_state:
        original_entry = original_optimizer_state[key]
        restored_entry = restored_optimizer_state[key]

        assert original_entry.keys() == restored_entry.keys()

        for name in original_entry:
            original_value = original_entry[name]
            restored_value = restored_entry[name]

            if isinstance(original_value, torch.Tensor):
                assert torch.equal(
                    original_value,
                    restored_value,
                )
            else:
                assert original_value == restored_value

    # ---------------------------------------------------------
    # Compare training state
    # ---------------------------------------------------------

    assert restored_state.step == state.step
    assert restored_state.epoch == state.epoch
    assert (
        restored_state.tokens_seen
        == state.tokens_seen
    )
    assert (
        restored_state.best_eval_loss
        == state.best_eval_loss
    )

