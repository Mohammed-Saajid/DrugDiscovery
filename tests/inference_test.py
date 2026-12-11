import numpy as np
import pytest
import tensorflow as tf

from src.inference import generate_drug_batch, sample_from_logits


class TinyTokenizer:
    word_index = {"<UNK>": 1, "<start>": 2, "<end>": 3, "[C]": 4, "[O]": 5}
    index_word = {value: key for key, value in word_index.items()}

    def texts_to_sequences(self, texts):
        return [
            [self.word_index[token] for token in text.split() if token in self.word_index]
            for text in texts
        ]


class ScriptedModel:
    def __init__(self):
        self.inputs = []

    def __call__(self, inputs, training=False):
        values = inputs.numpy()
        self.inputs.append(values.copy())
        logits = np.full((len(values), values.shape[1], 6), -10.0, dtype=np.float32)
        next_token_by_length = {1: 4, 2: 5, 3: 3}
        for row_index, row in enumerate(values):
            length = int(np.count_nonzero(row))
            logits[row_index, length - 1, next_token_by_length[length]] = 10.0
        return tf.convert_to_tensor(logits)


def test_generation_uses_training_aligned_right_padding():
    model = ScriptedModel()
    generated = generate_drug_batch(
        ["<start>"],
        model=model,
        tokenizer=TinyTokenizer(),
        max_length=5,
        next_words=4,
        top_k=1,
        end_token_id=3,
        min_length_before_eos=0,
    )

    assert generated == ["<start> [C] [O]"]
    assert model.inputs[0].tolist() == [[2, 0, 0, 0, 0]]
    assert model.inputs[1].tolist() == [[2, 4, 0, 0, 0]]


def test_top_k_is_capped_to_available_vocabulary():
    sampled = sample_from_logits(
        tf.constant([[-float("inf"), -float("inf"), 0.0]]),
        top_k=10,
    )

    assert sampled.shape == (1,)
    assert int(sampled[0]) == 2


def test_generation_rejects_prompts_that_leave_insufficient_positions():
    with pytest.raises(ValueError, match="available sequence positions"):
        generate_drug_batch(
            ["<start> [C]"],
            model=ScriptedModel(),
            tokenizer=TinyTokenizer(),
            max_length=3,
            next_words=2,
        )
