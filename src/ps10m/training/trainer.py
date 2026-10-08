from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR

from .callbacks import TrainingCallback
from .checkpoint import save_checkpoint
from .config import TrainingConfig
from .evaluator import evaluate_model
from .loss import causal_language_model_loss
from .metrics import TrainingMetrics
from .state import TrainingState
from .utils.throughput import ThroughputMeter


class Trainer:
    """Minimal production-oriented training loop for PS-10M."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        scheduler: LambdaLR,
        train_loader: Iterable[dict[str, Tensor]],
        config: TrainingConfig,
        device: torch.device,
        eval_loader: Iterable[dict[str, Tensor]] | None = None,
        callbacks: list[TrainingCallback] | None = None,
        state: TrainingState | None = None,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_loader = train_loader
        self.eval_loader = eval_loader
        self.config = config
        self.device = device

        self.state = state or TrainingState()
        self.metrics = TrainingMetrics()
        self.throughput = ThroughputMeter()

        self.callbacks = callbacks or []

        self.model.to(self.device)
        self.scaler = torch.amp.GradScaler('cuda', enabled=(self.device.type == 'cuda'))

    def _forward_loss(
        self,
        batch: dict[str, Tensor],
    ) -> tuple[Tensor, int]:
        input_ids = batch["input_ids"].to(self.device)
        labels = batch["labels"].to(self.device)

        attention_mask = batch.get("attention_mask")

        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        if isinstance(outputs, Tensor):
            logits = outputs
        elif hasattr(outputs, "logits"):
            logits = outputs.logits
        elif isinstance(outputs, dict) and "logits" in outputs:
            logits = outputs["logits"]
        else:
            raise TypeError(
                "model output must be a Tensor, "
                "object with .logits, or dict containing 'logits'"
            )

        loss = causal_language_model_loss(
            logits=logits,
            labels=labels,
        )

        tokens = int(
            (labels[:, 1:] != -100).sum().item()
        )

        return loss, tokens

    def _run_evaluation(self) -> None:
        if self.eval_loader is None:
            return

        metrics = evaluate_model(
            model=self.model,
            batches=self.eval_loader,
            device=self.device,
            max_batches=self.config.eval_batches,
        )

        self.state.update_best(
            metrics["loss"]
        )

        for callback in self.callbacks:
            callback.on_evaluation(
                self.state,
                metrics,
            )

    def _save(self, filename: str) -> None:
        save_checkpoint(
            path=self.config.checkpoint_dir / filename,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            state=self.state,
        )

    def train(self) -> TrainingState:
        """Run training until max_steps is reached."""

        self.model.train()

        for callback in self.callbacks:
            callback.on_train_start(self.state)

        data_iterator = iter(self.train_loader)

        try:
            while self.state.step < self.config.max_steps:
                self.optimizer.zero_grad(
                    set_to_none=True
                )

                accumulated_tokens = 0

                for _ in range(
                    self.config.gradient_accumulation_steps
                ):
                    try:
                        batch = next(data_iterator)
                    except StopIteration:
                        data_iterator = iter(
                            self.train_loader
                        )
                        batch = next(data_iterator)
                        self.state.epoch += 1

                    is_cuda = self.device.type == "cuda"
                    autocast_device = "cuda" if is_cuda else "cpu"
                    autocast_dtype = torch.float16 if is_cuda else torch.bfloat16
                    
                    with torch.autocast(device_type=autocast_device, dtype=autocast_dtype, enabled=is_cuda):
                        loss, tokens = self._forward_loss(
                            batch
                        )

                        scaled_loss = (
                            loss
                            / self.config.gradient_accumulation_steps
                        )

                    if is_cuda:
                        self.scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()

                    accumulated_tokens += tokens

                if is_cuda:
                    self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.max_grad_norm,
                )

                if is_cuda:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.scheduler.step()

                self.state.advance(
                    tokens=accumulated_tokens
                )

                self.metrics.update(
                    loss=float(loss.item()),
                    tokens=accumulated_tokens,
                )

                self.throughput.update(
                    accumulated_tokens
                )

                current_lr = self.optimizer.param_groups[0][
                    "lr"
                ]

                step_metrics = {
                    "loss": float(loss.item()),
                    "learning_rate": float(current_lr),
                    "tokens": accumulated_tokens,
                    "tokens_per_second": (
                        self.throughput.tokens_per_second
                    ),
                }

                for callback in self.callbacks:
                    callback.on_step_end(
                        self.state,
                        step_metrics,
                    )

                if (
                    self.state.step
                    % self.config.eval_every
                    == 0
                ):
                    self._run_evaluation()

                if (
                    self.state.step
                    % self.config.save_every
                    == 0
                ):
                    self._save(
                        f"step_{self.state.step}.pt"
                    )

        except KeyboardInterrupt:
            self._save("interrupt.pt")
            raise

        finally:
            for callback in self.callbacks:
                callback.on_train_end(self.state)

        self._save("latest.pt")

        return self.state

