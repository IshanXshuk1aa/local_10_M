from __future__ import annotations

import torch


def test_training_smoke():
    """
    Minimal end-to-end gradient test.

    Verifies:
    - model can execute a forward pass
    - loss is finite
    - gradients are produced
    - optimizer updates parameters
    """

    from ps10m.model.architecture import build_architecture
    from ps10m.training.loss import causal_language_model_loss
    from ps10m.training.optimizer import create_optimizer

    # Import the project's existing configuration loader.
    from ps10m.config import load_model_config

    config = load_model_config(
        "configs/model/ps10m.yaml"
    )

    model = build_architecture(config)

    device = torch.device("cpu")
    model.to(device)
    model.train()

    optimizer = create_optimizer(
        model=model,
        learning_rate=1e-4,
    )

    batch_size = 1
    sequence_length = 16

    input_ids = torch.randint(
        low=0,
        high=config.vocab_size,
        size=(batch_size, sequence_length),
        dtype=torch.long,
        device=device,
    )

    labels = input_ids.clone()

    before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }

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

    assert torch.isfinite(loss).item(), (
        f"Loss is not finite: {loss.item()}"
    )

    loss.backward()

    gradient_found = False

    for parameter in model.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(
                parameter.grad
            ).all()

            gradient_found = True

    assert gradient_found, (
        "No gradients were produced."
    )

    optimizer.step()

    changed = False

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue

        if not torch.equal(
            before[name],
            parameter.detach(),
        ):
            changed = True
            break

    assert changed, (
        "Optimizer step did not modify any "
        "trainable parameter."
    )

