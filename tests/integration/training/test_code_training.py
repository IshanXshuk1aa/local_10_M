from __future__ import annotations

from pathlib import Path
import pytest
import torch

from ps10m.config import load_model_config
from ps10m.data.code_dataset import CodeDataset
from ps10m.data.collator import CausalLanguageModelCollator
from ps10m.model.architecture import build_architecture, PS10MModel
from ps10m.training.checkpoint import load_checkpoint, save_checkpoint
from ps10m.training.loss import causal_language_model_loss
from ps10m.training.optimizer import create_optimizer
from ps10m.training.scheduler import create_cosine_scheduler
from ps10m.training.state import TrainingState


class Tokenizer8192:
    """Deterministic tokenizer with 8192 vocabulary for testing."""

    def __init__(self) -> None:
        self.vocab_size = 8192
        self.pad_id = 0
        self.unk_id = 1
        self.bos_id = 2
        self.eos_id = 3

    def encode(self, text: str) -> list[int]:
        # Encode characters into valid token IDs [4, 8191]
        return [4 + ((ord(c) * 31 + idx) % (8192 - 4)) for idx, c in enumerate(text)]


def test_code_training_smoke_step(tmp_path: Path):
    """
    End-to-end smoke test verifying:
    dataset -> tokenizer -> batch -> forward -> logits [B, T, 8192] ->
    causal LM loss -> backward -> optimizer.step() -> checkpoint save -> checkpoint load.
    """
    torch.manual_seed(42)

    batch_size = 2
    sequence_length = 32
    vocab_size = 8192

    # 1. Dataset & Tokenizer
    sample_data = [
        {
            "prompt": "Write a Python function to add two numbers.",
            "completion": "def add(a, b):\n    return a + b",
        },
        {
            "text": "int main() {\n    std::cout << \"Hello\" << std::endl;\n    return 0;\n}",
        },
    ]

    tokenizer = Tokenizer8192()
    dataset = CodeDataset(
        data=sample_data,
        tokenizer=tokenizer,
        max_length=sequence_length,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=3,
    )
    collator = CausalLanguageModelCollator()
    batch = collator([dataset[0], dataset[1]])

    assert batch["input_ids"].shape == (batch_size, sequence_length)
    assert batch["labels"].shape == (batch_size, sequence_length)

    # 2. Build PS10M model with standard config or 2-layer test configuration
    config_path = Path("configs/model/ps10m.yaml")
    if config_path.exists():
        cfg = load_model_config(config_path)
        # Use smaller number of layers (2) for fast smoke test execution
        model = PS10MModel(
            vocab_size=vocab_size,
            hidden_size=cfg.hidden_size,
            num_layers=2,
            num_attention_heads=cfg.num_attention_heads,
            num_key_value_heads=cfg.num_key_value_heads,
            intermediate_size=cfg.intermediate_size,
            max_position_embeddings=cfg.max_position_embeddings,
        )
    else:
        model = PS10MModel(
            vocab_size=vocab_size,
            hidden_size=256,
            num_layers=2,
            num_attention_heads=8,
            num_key_value_heads=8,
            intermediate_size=688,
            max_position_embeddings=2048,
        )

    model.train()
    optimizer = create_optimizer(model, learning_rate=1e-3)
    scheduler = create_cosine_scheduler(optimizer, warmup_steps=2, total_steps=10)

    # 3. Model Forward
    input_ids = batch["input_ids"]
    labels = batch["labels"]

    logits = model(input_ids)

    # 4. Verify tensor shape: [batch_size, sequence_length, 8192]
    assert logits.shape == (batch_size, sequence_length, 8192), f"Expected {(batch_size, sequence_length, 8192)}, got {logits.shape}"

    # 5. Verify no NaNs and no infinities
    assert not torch.isnan(logits).any(), "Logits contain NaN"
    assert not torch.isinf(logits).any(), "Logits contain Inf"
    assert torch.isfinite(logits).all(), "Logits are not all finite"

    # 6. Causal LM loss
    loss = causal_language_model_loss(logits=logits, labels=labels)
    assert torch.isfinite(loss), "Loss must be finite"
    assert not torch.isnan(loss), "Loss is NaN"
    assert loss.item() > 0.0, "Loss should be positive"

    # 7. Backward
    optimizer.zero_grad(set_to_none=True)
    loss.backward()

    # 8. Verify gradients exist
    has_grad = False
    for p in model.parameters():
        if p.requires_grad:
            assert p.grad is not None, "Parameter grad is None after backward"
            if torch.any(p.grad != 0):
                has_grad = True
    assert has_grad, "At least one parameter must have a non-zero gradient"

    # 9. Optimizer step updates parameters
    # Pick first parameter to track change
    target_param = next(p for p in model.parameters() if p.requires_grad)
    param_before = target_param.detach().clone()

    optimizer.step()
    scheduler.step()

    param_after = target_param.detach().clone()
    assert not torch.equal(param_before, param_after), "Optimizer did not update parameter"

    # 10. Checkpoint save & restore
    checkpoint_path = tmp_path / "smoke_checkpoint.pt"
    state = TrainingState(step=1, epoch=0, tokens_seen=batch_size * sequence_length, best_eval_loss=float(loss.item()))

    save_checkpoint(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        state=state,
    )
    assert checkpoint_path.exists(), "Checkpoint file was not created"

    # Create new model instance to restore
    restored_model = PS10MModel(
        vocab_size=vocab_size,
        hidden_size=256,
        num_layers=2,
        num_attention_heads=8,
        num_key_value_heads=8,
        intermediate_size=688,
        max_position_embeddings=2048,
    )
    restored_optimizer = create_optimizer(restored_model, learning_rate=1e-3)
    restored_scheduler = create_cosine_scheduler(restored_optimizer, warmup_steps=2, total_steps=10)

    restored_state = load_checkpoint(
        path=checkpoint_path,
        model=restored_model,
        optimizer=restored_optimizer,
        scheduler=restored_scheduler,
    )

    assert restored_state.step == 1
    assert restored_state.tokens_seen == batch_size * sequence_length

    # Verify model weights are restored identically
    for p1, p2 in zip(model.parameters(), restored_model.parameters()):
        assert torch.equal(p1, p2), "Restored model parameters do not match saved model"

    # Forward on restored model matches
    restored_model.eval()
    with torch.no_grad():
        restored_logits = restored_model(input_ids)
        assert torch.allclose(restored_logits, model(input_ids), atol=1e-5)
