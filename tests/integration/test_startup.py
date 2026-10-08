from pathlib import Path

from ps10m.config import load_model_config
from ps10m.utils import configure_logging, get_logger


def test_application_startup():
    configure_logging()

    logger = get_logger("ps10m.test")

    config = load_model_config(
        Path("configs/model/ps10m.yaml")
    )

    logger.info(
        "Loaded model configuration: %s",
        config.name,
    )

    assert config.name == "ps10m"