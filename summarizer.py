
from transformers import pipeline
from functools import lru_cache
import torch

MODEL_NAME = "sshleifer/distilbart-cnn-6-6"

@lru_cache(maxsize=1)
def load_model():
    device = 0 if torch.cuda.is_available() else -1

    return pipeline(
        "summarization",
        model=MODEL_NAME,
        device=device
    )


def summarize_text(text, max_length=130, min_length=30):
    if not text or not text.strip():
        raise ValueError("Please enter some text to summarize.")

    text = text.strip()

    if len(text.split()) < 30:
        raise ValueError("Please enter at least 30 words.")

    model = load_model()

    result = model(
        text,
        max_length=max_length,
        min_length=min_length,
        do_sample=False,
        truncation=True
    )

    return result[0]["summary_text"]
