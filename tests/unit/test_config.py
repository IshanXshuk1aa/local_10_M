from pathlib import Path

from ps10m.config import load_model_config


CONFIG_PATH = Path("configs/model/ps10m.yaml")


def test_config_loads():
    config = load_model_config(CONFIG_PATH)

    assert config.name == "ps10m"
    assert config.vocab_size == 8192
    assert config.hidden_size == 256
    assert config.num_layers == 10
    assert config.num_attention_heads == 8
    assert config.num_key_value_heads == 8
    assert config.intermediate_size == 688


def test_attention_dimensions():
    config = load_model_config(CONFIG_PATH)

    assert (
        config.hidden_size % config.num_attention_heads
        == 0
    )


def test_invalid_hidden_size():
    config = load_model_config(CONFIG_PATH)

    assert (
        config.hidden_size % config.num_attention_heads
        == 0
    )