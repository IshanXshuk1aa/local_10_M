from pydantic import BaseModel, Field, model_validator


class ModelConfig(BaseModel):
    """Validated configuration for the PS-10M Transformer."""

    name: str = Field(min_length=1)

    vocab_size: int = Field(gt=0)

    hidden_size: int = Field(gt=0)
    num_layers: int = Field(gt=0)

    num_attention_heads: int = Field(gt=0)
    num_key_value_heads: int = Field(gt=0)

    intermediate_size: int = Field(gt=0)

    max_position_embeddings: int = Field(gt=0)

    target_parameters: int = Field(gt=0)
    max_parameter_error: float = Field(gt=0)

    normalization: str
    position_encoding: str
    activation: str

    use_bias: bool = False
    tie_word_embeddings: bool = True

    @model_validator(mode="after")
    def validate_architecture(self) -> "ModelConfig":
        """Validate Transformer architectural constraints."""

        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                "hidden_size must be divisible by num_attention_heads"
            )

        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                "num_attention_heads must be divisible by "
                "num_key_value_heads"
            )

        if self.num_key_value_heads > self.num_attention_heads:
            raise ValueError(
                "num_key_value_heads cannot exceed num_attention_heads"
            )

        if self.normalization.lower() != "rmsnorm":
            raise ValueError("Only RMSNorm is currently supported")

        if self.position_encoding.lower() != "rope":
            raise ValueError("Only RoPE is currently supported")

        if self.activation.lower() != "swiglu":
            raise ValueError("Only SwiGLU is currently supported")

        if self.tie_word_embeddings is False:
            raise ValueError(
                "PS-10M requires tied input embeddings and LM head."
            )

        if self.max_parameter_error <= 0:
            raise ValueError(
                "max_parameter_error must be greater than zero."
            )

        return self