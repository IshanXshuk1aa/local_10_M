from pathlib import Path

from ps10m.config import load_model_config
from ps10m.model.architecture import build_architecture


CONFIG_PATH = Path("configs/model/ps10m.yaml")


def test_architecture_builds():
    config = load_model_config(CONFIG_PATH)

    architecture = build_architecture(config)

    assert architecture.total_parameters == 10_007_808


def test_parameter_error():
    config = load_model_config(CONFIG_PATH)

    architecture = build_architecture(config)

    assert architecture.parameter_error == 7_808


def test_parameter_error_percentage():
    config = load_model_config(CONFIG_PATH)

    architecture = build_architecture(config)

    assert architecture.parameter_error_percent < 0.1


def test_tied_embeddings():
    config = load_model_config(CONFIG_PATH)

    assert config.tie_word_embeddings is True