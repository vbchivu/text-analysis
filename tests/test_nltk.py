import os
import nltk
import pytest


def test_nltk_path_print():
    print("nltk.data.path =", nltk.data.path)


def test_have_punkt_and_stopwords():
    # Prefer repo vendor if present
    if os.path.isdir("./nltk_data"):
        if "./nltk_data" not in nltk.data.path:
            nltk.data.path.insert(0, "./nltk_data")

    # Should not raise
    nltk.data.find("tokenizers/punkt")
    nltk.data.find("corpora/stopwords")


def test_word_tokenize_roundtrip():
    from nltk.tokenize import word_tokenize

    text = "Outside is sunny, yet I will go to the bank to pay my bill."
    tokens = word_tokenize(text)
    assert "Outside" in tokens and "," in tokens and "." in tokens
