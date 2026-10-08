from dataclasses import dataclass


@dataclass(frozen=True)
class ParameterBreakdown:
    """Parameter count broken down by architectural component."""

    token_embedding: int
    attention_per_layer: int
    ffn_per_layer: int
    norm_per_layer: int
    transformer_layers: int
    final_norm: int
    lm_head: int
    total: int

    @property
    def embedding_fraction(self) -> float:
        """Fraction of total parameters used by token embeddings."""

        return self.token_embedding / self.total

    @property
    def body_parameters(self) -> int:
        """Parameters excluding token embedding and LM head."""

        return (
            self.total
            - self.token_embedding
            - self.lm_head
        )


def count_linear_parameters(
    input_features: int,
    output_features: int,
    use_bias: bool = False,
) -> int:
    """Count parameters in a linear layer."""

    weights = input_features * output_features

    if use_bias:
        return weights + output_features

    return weights


def count_embedding_parameters(
    vocab_size: int,
    hidden_size: int,
) -> int:
    """Count parameters in a token embedding matrix."""

    return vocab_size * hidden_size


def count_attention_parameters(
    hidden_size: int,
    num_attention_heads: int,
    num_key_value_heads: int,
    use_bias: bool = False,
) -> int:
    """
    Count parameters in causal self-attention.

    For standard multi-head attention:
        Q = hidden -> hidden
        K = hidden -> hidden
        V = hidden -> hidden
        O = hidden -> hidden

    For GQA/MQA:
        Q = hidden -> hidden
        K = hidden -> kv_hidden
        V = hidden -> kv_hidden
        O = hidden -> hidden
    """

    head_dim = hidden_size // num_attention_heads

    query_parameters = count_linear_parameters(
        hidden_size,
        hidden_size,
        use_bias,
    )

    kv_hidden_size = num_key_value_heads * head_dim

    key_parameters = count_linear_parameters(
        hidden_size,
        kv_hidden_size,
        use_bias,
    )

    value_parameters = count_linear_parameters(
        hidden_size,
        kv_hidden_size,
        use_bias,
    )

    output_parameters = count_linear_parameters(
        hidden_size,
        hidden_size,
        use_bias,
    )

    return (
        query_parameters
        + key_parameters
        + value_parameters
        + output_parameters
    )


def count_swiglu_parameters(
    hidden_size: int,
    intermediate_size: int,
    use_bias: bool = False,
) -> int:
    """
    Count SwiGLU parameters.

    SwiGLU uses three projections:

        gate: hidden -> intermediate
        up:   hidden -> intermediate
        down: intermediate -> hidden
    """

    gate = count_linear_parameters(
        hidden_size,
        intermediate_size,
        use_bias,
    )

    up = count_linear_parameters(
        hidden_size,
        intermediate_size,
        use_bias,
    )

    down = count_linear_parameters(
        intermediate_size,
        hidden_size,
        use_bias,
    )

    return gate + up + down


def count_rmsnorm_parameters(hidden_size: int) -> int:
    """Count learnable RMSNorm scale parameters."""

    return hidden_size


def count_model_parameters(
    vocab_size: int,
    hidden_size: int,
    num_layers: int,
    num_attention_heads: int,
    num_key_value_heads: int,
    intermediate_size: int,
    use_bias: bool = False,
    tie_word_embeddings: bool = True,
) -> ParameterBreakdown:
    """Calculate the complete Transformer parameter count."""

    if not tie_word_embeddings:
        raise ValueError(
            "PS-10M requires tied input embeddings and LM head."
        )

    token_embedding = count_embedding_parameters(
        vocab_size,
        hidden_size,
    )

    attention_per_layer = count_attention_parameters(
        hidden_size,
        num_attention_heads,
        num_key_value_heads,
        use_bias,
    )

    ffn_per_layer = count_swiglu_parameters(
        hidden_size,
        intermediate_size,
        use_bias,
    )

    # Two RMSNorm layers per Transformer block.
    norm_per_layer = 2 * count_rmsnorm_parameters(
        hidden_size
    )

    transformer_layers = num_layers * (
        attention_per_layer
        + ffn_per_layer
        + norm_per_layer
    )

    final_norm = count_rmsnorm_parameters(hidden_size)

    # Tied LM head introduces zero additional parameters.
    lm_head = 0

    total = (
        token_embedding
        + transformer_layers
        + final_norm
    )

    return ParameterBreakdown(
        token_embedding=token_embedding,
        attention_per_layer=attention_per_layer,
        ffn_per_layer=ffn_per_layer,
        norm_per_layer=norm_per_layer,
        transformer_layers=transformer_layers,
        final_norm=final_norm,
        lm_head=lm_head,
        total=total,
    )