import csv

import pytest
import tensorflow as tf

from src.model import TransformerDecoderModel
from src.research import (
    _paired_differences,
    _write_csv,
    canonicalize_dataset,
    decode_generated_text,
    evaluate_generated_molecules,
    match_transformer_parameters,
    split_dataset,
    transformer_parameter_count,
)


def test_canonicalize_dataset_counts_invalid_and_duplicate_rows():
    canonical, report = canonicalize_dataset(iter(["CCO", "OCC", "not-a-smiles", ""]))

    assert canonical == ["CCO"]
    assert report == {
        "input_count": 4,
        "invalid_count": 2,
        "duplicate_count": 1,
        "unique_valid_count": 1,
    }


def test_decode_generated_text_marks_invalid_selfies_as_failed():
    assert decode_generated_text(
        ["<start> [invalid] <end>", "<start> [C] <end>"]
    ) == [None, "C"]


def test_split_dataset_has_disjoint_training_validation_and_test_sets():
    smiles = ["C" * carbon_count for carbon_count in range(1, 21)]
    training, validation, test = split_dataset(smiles, seed=7)

    assert not set(training) & set(validation)
    assert not set(training) & set(test)
    assert not set(validation) & set(test)
    assert len(training) + len(validation) + len(test) == len(smiles)


def test_transformer_parameter_estimate_matches_built_model():
    model = TransformerDecoderModel(
        embedding_dim=8,
        sequence_length=6,
        num_heads=2,
        dff=16,
        vocab_size=20,
    )
    model(tf.ones((1, 6), dtype=tf.int32))

    estimated = transformer_parameter_count(
        hidden_dim=8,
        sequence_length=6,
        vocab_size=20,
        num_heads=2,
        dff_ratio=2,
    )
    matched = match_transformer_parameters(
        target_parameter_count=estimated,
        sequence_length=6,
        vocab_size=20,
        num_heads=2,
        dff_ratio=2,
        tolerance=0,
        max_hidden_dim=16,
    )

    assert estimated == model.count_params()
    assert matched == (8, 16, estimated)


def test_generation_metrics_track_invalid_disconnected_duplicate_and_novel():
    metrics, rows = evaluate_generated_molecules(
        ["CCO", "OCC", "CCN", "C.C", "not-a-smiles"],
        ["CCO"],
    )

    assert metrics["generated_count"] == 5
    assert metrics["validity_rate"] == pytest.approx(0.8)
    assert metrics["connected_rate"] == pytest.approx(0.75)
    assert metrics["uniqueness_rate"] == pytest.approx(0.75)
    assert metrics["novelty_rate"] == pytest.approx(2 / 3)
    assert metrics["mean_qed"] is not None
    assert metrics["mean_sa_score"] is not None
    assert len(rows) == 5
    assert rows[-1]["valid"] is False


def test_write_csv_supports_model_specific_result_fields(tmp_path):
    output = tmp_path / "results.csv"
    _write_csv(
        output,
        [
            {"architecture": "memory", "parameters": 100},
            {"architecture": "transformer", "parameters": 101, "hidden_dim": 8},
        ],
    )

    with output.open(newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))

    assert rows == [
        {"architecture": "memory", "parameters": "100", "hidden_dim": ""},
        {"architecture": "transformer", "parameters": "101", "hidden_dim": "8"},
    ]


def test_paired_differences_compares_models_for_each_seed_and_size():
    rows = _paired_differences(
        [
            {"architecture": "memory", "seed": 42, "train_size": 5000, "validity_rate": 0.8},
            {
                "architecture": "transformer",
                "seed": 42,
                "train_size": 5000,
                "validity_rate": 0.7,
            },
        ]
    )

    assert rows == [
        {
            "seed": 42,
            "train_size": 5000,
            "metric": "validity_rate",
            "memory": 0.8,
            "transformer": 0.7,
            "memory_minus_transformer": pytest.approx(0.1),
        }
    ]
