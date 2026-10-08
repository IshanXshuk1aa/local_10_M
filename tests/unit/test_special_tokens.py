from ps10m.tokenizer.special_tokens import SpecialTokens


def test_special_tokens_are_unique():
    tokens = SpecialTokens().all_tokens

    assert len(tokens) == len(set(tokens))


def test_required_special_tokens_exist():
    tokens = SpecialTokens()

    assert tokens.pad == "<pad>"
    assert tokens.unk == "<unk>"
    assert tokens.bos == "<bos>"
    assert tokens.eos == "<eos>"

    assert tokens.user == "<user>"
    assert tokens.assistant == "<assistant>"

    assert tokens.tool == "<tool>"
    assert tokens.tool_result == "<tool_result>"