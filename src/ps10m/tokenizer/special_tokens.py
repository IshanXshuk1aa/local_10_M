from dataclasses import dataclass


@dataclass(frozen=True)
class SpecialTokens:
    """Special tokens used by PS-10M."""

    pad: str = "<pad>"
    unk: str = "<unk>"
    bos: str = "<bos>"
    eos: str = "<eos>"

    user: str = "<user>"
    assistant: str = "<assistant>"

    tool: str = "<tool>"
    tool_result: str = "<tool_result>"

    @property
    def all_tokens(self) -> tuple[str, ...]:
        return (
            self.pad,
            self.unk,
            self.bos,
            self.eos,
            self.user,
            self.assistant,
            self.tool,
            self.tool_result,
        )