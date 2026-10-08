from ps10m.model.parameter_count import (
    count_attention_parameters,
    count_embedding_parameters,
    count_model_parameters,
    count_rmsnorm_parameters,
    count_swiglu_parameters,
)


def test_embedding_count():
    assert count_embedding_parameters(
        vocab_size=8192,
        hidden_size=256,
    ) == 2_097_152


def test_rmsnorm_count():
    assert count_rmsnorm_parameters(256) == 256


def test_attention_count():
    assert count_attention_parameters(
        hidden_size=256,
        num_attention_heads=8,
        num_key_value_heads=8,
        use_bias=False,
    ) == 262_144


def test_swiglu_count():
    assert count_swiglu_parameters(
        hidden_size=256,
        intermediate_size=688,
        use_bias=False,
    ) == 528_384


def test_complete_model_count():
    result = count_model_parameters(
        vocab_size=8192,
        hidden_size=256,
        num_layers=10,
        num_attention_heads=8,
        num_key_value_heads=8,
        intermediate_size=688,
        use_bias=False,
        tie_word_embeddings=True,
    )

    assert result.total == 10_007_808


def test_embedding_fraction():
    result = count_model_parameters(
        vocab_size=8192,
        hidden_size=256,
        num_layers=10,
        num_attention_heads=8,
        num_key_value_heads=8,
        intermediate_size=688,
        use_bias=False,
        tie_word_embeddings=True,
    )

    assert result.embedding_fraction < 0.22
    