from nltk.tokenize import TreebankWordTokenizer, word_tokenize

SENTENCE = "Outside is sunny, yet I will go to the bank to pay my bill."


def test_treebank_tokenizer_does_not_require_models():
    tokens = TreebankWordTokenizer().tokenize(SENTENCE)
    assert tokens[:4] == ["Outside", "is", "sunny", ","]
    assert tokens[-1] == "."


def test_word_tokenize_works_with_punkt():
    # This will pass if ensure_nltk.py ran
    tokens = word_tokenize(SENTENCE)
    assert tokens[:4] == ["Outside", "is", "sunny", ","]
    assert tokens[-1] == "."
