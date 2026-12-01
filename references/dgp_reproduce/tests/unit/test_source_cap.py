"""The source cap cuts only over-long listed nodes, leaves the input list untouched, and counts what it cut."""
from dgp_repro.summarization.pipeline import cap_source_tokens


class WordTokenizer:
    """One token per word, the two tokenizer calls cap_source_tokens uses."""

    def __call__(self, text, add_special_tokens=False):
        return type("Encoding", (), {"input_ids": text.split()})

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(ids)


def test_caps_only_listed_over_long_nodes():
    texts = ["a b c d e", "a b", "a b c d e"]
    capped, cut = cap_source_tokens(texts, [0, 1], WordTokenizer(), 3)
    assert capped == ["a b c", "a b", "a b c d e"]     # node 2 is not listed, node 1 is short
    assert cut == 1
    assert texts[0] == "a b c d e"
