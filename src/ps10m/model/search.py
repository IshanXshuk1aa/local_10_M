from dataclasses import dataclass


@dataclass(frozen=True)
class ArchitectureCandidate:
    """Candidate Transformer architecture."""

    vocab_size: int
    hidden_size: int
    num_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    intermediate_size: int
    parameters: int

    @property
    def parameter_error(self) -> int:
        return self.parameters - 10_000_000

    @property
    def absolute_error(self) -> int:
        return abs(self.parameter_error)


def calculate_parameters(
    vocab_size: int,
    hidden_size: int,
    num_layers: int,
    num_attention_heads: int,
    num_key_value_heads: int,
    intermediate_size: int,
) -> int:
    """Calculate parameters for a candidate architecture."""

    if hidden_size % num_attention_heads != 0:
        raise ValueError(
            "hidden_size must be divisible by num_attention_heads"
        )

    head_dim = hidden_size // num_attention_heads

    attention = (
        hidden_size * hidden_size
        + hidden_size * (num_key_value_heads * head_dim)
        + hidden_size * (num_key_value_heads * head_dim)
        + hidden_size * hidden_size
    )

    ffn = 3 * hidden_size * intermediate_size

    norms = 2 * hidden_size

    per_layer = attention + ffn + norms

    embedding = vocab_size * hidden_size

    final_norm = hidden_size

    return embedding + (
        num_layers * per_layer
    ) + final_norm


def search_architectures(
    target_parameters: int = 10_000_000,
    vocab_size: int = 8_192,
    hidden_sizes: tuple[int, ...] = (192, 224, 256, 288, 320),
    layer_counts: tuple[int, ...] = (6, 8, 10, 12, 14, 16),
    head_counts: tuple[int, ...] = (4, 8),
    intermediate_sizes: tuple[int, ...] = (
        512,
        544,
        576,
        608,
        640,
        672,
        688,
        704,
        736,
        768,
    ),
) -> list[ArchitectureCandidate]:
    """Search valid architectures near the target parameter count."""

    candidates: list[ArchitectureCandidate] = []

    for hidden_size in hidden_sizes:
        for num_layers in layer_counts:
            for num_heads in head_counts:

                if hidden_size % num_heads != 0:
                    continue

                for intermediate_size in intermediate_sizes:

                    parameters = calculate_parameters(
                        vocab_size=vocab_size,
                        hidden_size=hidden_size,
                        num_layers=num_layers,
                        num_attention_heads=num_heads,
                        num_key_value_heads=num_heads,
                        intermediate_size=intermediate_size,
                    )

                    candidates.append(
                        ArchitectureCandidate(
                            vocab_size=vocab_size,
                            hidden_size=hidden_size,
                            num_layers=num_layers,
                            num_attention_heads=num_heads,
                            num_key_value_heads=num_heads,
                            intermediate_size=intermediate_size,
                            parameters=parameters,
                        )
                    )

    candidates.sort(
        key=lambda candidate: candidate.absolute_error
    )

    return candidates