
import pytest
from summarizer import summarize_text


def test_empty_input():
    with pytest.raises(ValueError):
        summarize_text("")


def test_whitespace_input():
    with pytest.raises(ValueError):
        summarize_text("   ")


def test_short_input():
    with pytest.raises(ValueError):
        summarize_text("This is a very short text.")


def test_model_generates_summary(monkeypatch):
    import summarizer

    class FakeSummarizer:
        def __call__(self, text, **kwargs):
            return [{"summary_text": "This is a generated summary."}]

    monkeypatch.setattr(
        summarizer,
        "load_model",
        lambda: FakeSummarizer()
    )

    text = (
        "Artificial intelligence is transforming many industries. "
        "Machine learning helps computers learn from data. "
        "Deep learning uses neural networks to identify patterns. "
        "These technologies are widely used in healthcare, education "
        "and transportation."
    )

    result = summarize_text(text)

    assert isinstance(result, str)
    assert len(result) > 0
    assert result == "This is a generated summary."


def test_custom_summary_lengths(monkeypatch):
    import summarizer

    class FakeSummarizer:
        def __call__(self, text, **kwargs):
            assert kwargs["max_length"] == 100
            assert kwargs["min_length"] == 20
            return [{"summary_text": "Custom length summary."}]

    monkeypatch.setattr(
        summarizer,
        "load_model",
        lambda: FakeSummarizer()
    )

    text = (
        "Artificial intelligence is transforming many industries. "
        "Machine learning helps computers learn from data. "
        "Deep learning uses neural networks to identify patterns. "
        "These technologies are widely used in healthcare, education "
        "and transportation."
    )

    result = summarize_text(text, max_length=100, min_length=20)

    assert result == "Custom length summary."
