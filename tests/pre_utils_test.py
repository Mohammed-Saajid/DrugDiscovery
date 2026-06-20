# tests/test_selfies_utils.py

import pytest
import pandas as pd
import numpy as np
import tensorflow as tf

from src.preprocess import *


def test_tokenize_selfies_valid_and_invalid():
    # Valid SMILES
    tokens = tokenize_selfies("CCO")  # ethanol
    assert isinstance(tokens, list)
    assert all(isinstance(t, str) for t in tokens)
    assert len(tokens) > 0

    # Invalid SMILES returns empty list
    tokens_invalid = tokenize_selfies("INVALID!!")
    assert tokens_invalid == []


def test_build_vocab():
    df = pd.DataFrame({"smiles": ["CCO", "CCN"]})
    vocab = build_vocab(df)

    assert "<start>" in vocab
    assert "<end>" in vocab
    assert isinstance(vocab, list)
    assert len(vocab) == 2
    assert all(isinstance(tok, str) for tok in vocab)


def test_tokenizer_initialize():
    df = pd.DataFrame({"smiles": ["CCO", "CCN"]})
    tokenizer, vocab_size, _ = tokenizer_initialize(df)

    assert isinstance(tokenizer, tf.keras.preprocessing.text.Tokenizer)
    assert isinstance(vocab_size, int)
    assert vocab_size > 0

    # tokenizer must recognize <start> and <end>
    assert "<start>" in tokenizer.word_index
    assert "<end>" in tokenizer.word_index




