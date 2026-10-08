from pathlib import Path

import yaml

from .schemas import ModelConfig


def load_model_config(path: str | Path) -> ModelConfig:
    """
    Load and validate a model configuration from YAML.

    Args:
        path: Path to the YAML configuration.

    Returns:
        Validated ModelConfig.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        ValueError: If the YAML structure is invalid.
    """

    config_path = Path(path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        raw_config = yaml.safe_load(file)

    if not isinstance(raw_config, dict):
        raise ValueError("Configuration must contain a YAML mapping.")

    model_config = raw_config.get("model")

    if not isinstance(model_config, dict):
        raise ValueError(
            "Configuration must contain a 'model' section."
        )

    return ModelConfig(**model_config)