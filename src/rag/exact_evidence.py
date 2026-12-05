import re
import unicodedata


def normalize(text):

    text = unicodedata.normalize("NFC", text)

    return " ".join(text.split()).strip()


def exact_sentence_match(premise, hypothesis):

    if not isinstance(premise, str):
        return False

    if not isinstance(hypothesis, str):
        return False

    premise = normalize(premise)
    hypothesis = normalize(hypothesis)

    if not premise or not hypothesis:
        return False

    sentences = re.split(
        r"(?<=[.!?])\s+",
        premise
    )

    return any(
        hypothesis == sentence
        for sentence in sentences
    )
