"""Reproducible comparison of memory-augmented and standard Transformer models."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any, Iterable

import selfies as sf
import tensorflow as tf
from rdkit import Chem
from rdkit.Chem import FilterCatalog, QED, rdMolDescriptors
from rdkit.Contrib.SA_Score import sascorer
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from src.inference import generate_drug_batch
from src.loss import MaskedSparseCategoricalCrossentropy
from src.metrics import MaskedSparseCategoricalAccuracy
from src.model import TitansModel, TransformerDecoderModel
from src.preprocess import create_dataset, tokenize_selfies, tokenizer_initialize


PROPERTY_METRICS = (
    "mean_qed",
    "mean_sa_score",
    "mean_tpsa",
    "pains_alert_rate",
)
STUDY_METRICS = (
    "test_loss",
    "test_masked_accuracy",
    "validity_rate",
    "connected_rate",
    "uniqueness_rate",
    "novelty_rate",
    *PROPERTY_METRICS,
)


def canonicalize_dataset(smiles_values: Iterable[str]) -> tuple[list[str], dict[str, int]]:
    """Canonicalize valid SMILES and remove duplicate molecular structures."""
    values = list(smiles_values)
    canonical_smiles: list[str] = []
    seen: set[str] = set()
    invalid_count = 0
    duplicate_count = 0

    for value in values:
        if not isinstance(value, str) or not value.strip():
            invalid_count += 1
            continue
        molecule = Chem.MolFromSmiles(value)
        if molecule is None:
            invalid_count += 1
            continue
        canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
        if canonical in seen:
            duplicate_count += 1
            continue
        seen.add(canonical)
        canonical_smiles.append(canonical)

    return canonical_smiles, {
        "input_count": len(values),
        "invalid_count": invalid_count,
        "duplicate_count": duplicate_count,
        "unique_valid_count": len(canonical_smiles),
    }


def read_smiles_csv(path: Path) -> tuple[list[str], dict[str, int]]:
    with path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None or "smiles" not in reader.fieldnames:
            raise ValueError(f"{path} must contain a 'smiles' column")
        values = [row.get("smiles", "") for row in reader]
    canonical_smiles, report = canonicalize_dataset(values)
    trainable_smiles = [
        smiles for smiles in canonical_smiles if tokenize_selfies(smiles)
    ]
    report["selfies_tokenization_failure_count"] = (
        len(canonical_smiles) - len(trainable_smiles)
    )
    report["trainable_unique_count"] = len(trainable_smiles)
    return trainable_smiles, report


def split_dataset(
    smiles: list[str],
    seed: int,
    validation_fraction: float = 0.1,
    test_fraction: float = 0.1,
) -> tuple[list[str], list[str], list[str]]:
    if not 0 < validation_fraction < 1 or not 0 < test_fraction < 1:
        raise ValueError("validation_fraction and test_fraction must be between zero and one")
    if validation_fraction + test_fraction >= 1:
        raise ValueError("validation_fraction + test_fraction must be less than one")
    if len(smiles) < 3:
        raise ValueError("At least three unique valid molecules are required for data splitting")

    shuffled = list(smiles)
    random.Random(seed).shuffle(shuffled)
    test_count = max(1, round(len(shuffled) * test_fraction))
    validation_count = max(1, round(len(shuffled) * validation_fraction))
    if test_count + validation_count >= len(shuffled):
        raise ValueError("The dataset is too small for the requested validation and test fractions")

    test = shuffled[:test_count]
    validation = shuffled[test_count : test_count + validation_count]
    training_pool = shuffled[test_count + validation_count :]
    return training_pool, validation, test


def transformer_parameter_count(
    hidden_dim: int,
    sequence_length: int,
    vocab_size: int,
    num_heads: int,
    dff_ratio: float,
) -> int:
    """Estimate parameters for TransformerDecoderModel before constructing it."""
    if num_heads < 1:
        raise ValueError("num_heads must be positive")
    if hidden_dim < 1 or hidden_dim % num_heads:
        raise ValueError("hidden_dim must be positive and divisible by num_heads")
    if sequence_length < 1 or vocab_size < 1 or dff_ratio <= 0:
        raise ValueError("sequence_length, vocab_size, and dff_ratio must be positive")
    dff = max(4, round(hidden_dim * dff_ratio))
    return (
        2 * vocab_size * hidden_dim
        + sequence_length * hidden_dim
        + 4 * hidden_dim**2
        + 2 * hidden_dim * dff
        + dff
        + 9 * hidden_dim
        + vocab_size
    )


def match_transformer_parameters(
    target_parameter_count: int,
    sequence_length: int,
    vocab_size: int,
    num_heads: int,
    dff_ratio: float,
    tolerance: float = 0.05,
    max_hidden_dim: int = 2048,
) -> tuple[int, int, int]:
    """Choose the closest standard Transformer width within the requested tolerance."""
    if target_parameter_count <= 0:
        raise ValueError("target_parameter_count must be positive")
    if num_heads < 1:
        raise ValueError("num_heads must be positive")
    if tolerance < 0:
        raise ValueError("tolerance cannot be negative")

    candidates = []
    for hidden_dim in range(num_heads, max_hidden_dim + 1, num_heads):
        dff = max(4, round(hidden_dim * dff_ratio))
        estimated_count = transformer_parameter_count(
            hidden_dim,
            sequence_length,
            vocab_size,
            num_heads,
            dff_ratio,
        )
        relative_error = abs(estimated_count - target_parameter_count) / target_parameter_count
        candidates.append((relative_error, hidden_dim, dff, estimated_count))

    if not candidates:
        raise ValueError("max_hidden_dim must be at least num_heads")

    relative_error, hidden_dim, dff, estimated_count = min(candidates)
    if relative_error > tolerance:
        raise ValueError(
            "Could not match the memory model parameter count within tolerance "
            f"{tolerance:.1%}; closest Transformer has {estimated_count:,} parameters "
            f"({relative_error:.1%} difference). Increase --max-hidden-dim or "
            "--parameter-tolerance."
        )
    return hidden_dim, dff, estimated_count


def decode_generated_text(texts: Iterable[str]) -> list[str | None]:
    decoded: list[str | None] = []
    for text in texts:
        tokens = [
            token
            for token in text.split()
            if token not in {"<start>", "<end>", "<UNK>"}
        ]
        if not tokens:
            decoded.append(None)
            continue
        try:
            decoded.append(sf.decoder("".join(tokens)))
        except sf.DecoderError:
            decoded.append(None)
    return decoded


def sequence_statistics(smiles: Iterable[str], max_seq_length: int) -> dict[str, int | float]:
    token_lengths = [len(tokenize_selfies(value)) for value in smiles]
    tokenization_failures = sum(length == 0 for length in token_lengths)
    truncated_count = sum(length >= max_seq_length for length in token_lengths)
    sequence_count = len(token_lengths)
    return {
        "sequence_count": sequence_count,
        "tokenization_failure_count": tokenization_failures,
        "truncated_count": truncated_count,
        "truncated_rate": truncated_count / sequence_count if sequence_count else 0.0,
        "max_selfies_tokens": max(token_lengths, default=0),
    }


def evaluate_generated_molecules(
    generated_smiles: Iterable[str | None],
    training_smiles: Iterable[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Calculate validity, connectivity, diversity, novelty, and property metrics."""
    generated = list(generated_smiles)
    training_canonical, _ = canonicalize_dataset(training_smiles)
    training_set = set(training_canonical)

    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_catalog = FilterCatalog.FilterCatalog(params)

    valid_records: list[dict[str, Any]] = []
    molecule_rows: list[dict[str, Any]] = []
    for index, smiles in enumerate(generated):
        molecule = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles.strip() else None
        if molecule is None:
            molecule_rows.append(
                {
                    "generation_index": index,
                    "generated_smiles": smiles or "",
                    "canonical_smiles": "",
                    "valid": False,
                    "connected": False,
                    "pains_alert": "",
                    "qed": "",
                    "sa_score": "",
                    "tpsa": "",
                }
            )
            continue

        canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
        connected = len(Chem.GetMolFrags(molecule)) == 1
        pains_alert = pains_catalog.HasMatch(molecule)
        qed = float(QED.qed(molecule))
        sa_score = float(sascorer.calculateScore(molecule))
        tpsa = float(rdMolDescriptors.CalcTPSA(molecule))
        record = {
            "canonical_smiles": canonical,
            "connected": connected,
            "pains_alert": pains_alert,
            "qed": qed,
            "sa_score": sa_score,
            "tpsa": tpsa,
        }
        valid_records.append(record)
        molecule_rows.append(
            {
                "generation_index": index,
                "generated_smiles": smiles,
                "canonical_smiles": canonical,
                "valid": True,
                "connected": connected,
                "pains_alert": pains_alert,
                "qed": qed,
                "sa_score": sa_score,
                "tpsa": tpsa,
            }
        )

    unique_smiles = {record["canonical_smiles"] for record in valid_records}
    novel_smiles = unique_smiles - training_set
    valid_count = len(valid_records)
    unique_count = len(unique_smiles)

    def mean_metric(name: str) -> float | None:
        if not valid_records:
            return None
        return float(statistics.fmean(record[name] for record in valid_records))

    metrics = {
        "generated_count": len(generated),
        "valid_count": valid_count,
        "validity_rate": valid_count / len(generated) if generated else 0.0,
        "connected_count": sum(record["connected"] for record in valid_records),
        "connected_rate": (
            sum(record["connected"] for record in valid_records) / valid_count
            if valid_count
            else 0.0
        ),
        "unique_count": unique_count,
        "uniqueness_rate": unique_count / valid_count if valid_count else 0.0,
        "novel_count": len(novel_smiles),
        "novelty_rate": len(novel_smiles) / unique_count if unique_count else 0.0,
        "pains_alert_rate": (
            sum(record["pains_alert"] for record in valid_records) / valid_count
            if valid_count
            else 0.0
        ),
        "mean_qed": mean_metric("qed"),
        "mean_sa_score": mean_metric("sa_score"),
        "mean_tpsa": mean_metric("tpsa"),
    }
    return metrics, molecule_rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as json_file:
        json.dump(value, json_file, indent=2, allow_nan=False)


def _sha256_lines(values: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(value.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _make_model(
    architecture: str,
    sequence_length: int,
    vocab_size: int,
    embedding_dim: int,
    num_heads: int,
    dff: int,
    parameter_tolerance: float,
    max_hidden_dim: int,
) -> tuple[tf.keras.Model, dict[str, Any]]:
    if architecture == "memory":
        model = TitansModel(
            embedding_dim=embedding_dim,
            sequence_length=sequence_length,
            num_heads=num_heads,
            dff=dff,
            vocab_size=vocab_size,
        )
        model(tf.ones((1, sequence_length), dtype=tf.int32))
        return model, {
            "architecture": architecture,
            "parameter_count": int(model.count_params()),
            "hidden_dim": embedding_dim,
            "dff": dff,
            "parameter_relative_error": 0.0,
        }

    memory_model = TitansModel(
        embedding_dim=embedding_dim,
        sequence_length=sequence_length,
        num_heads=num_heads,
        dff=dff,
        vocab_size=vocab_size,
    )
    memory_model(tf.ones((1, sequence_length), dtype=tf.int32))
    target_parameters = int(memory_model.count_params())
    del memory_model

    hidden_dim, baseline_dff, estimated_parameters = match_transformer_parameters(
        target_parameter_count=target_parameters,
        sequence_length=sequence_length,
        vocab_size=vocab_size,
        num_heads=num_heads,
        dff_ratio=dff / embedding_dim,
        tolerance=parameter_tolerance,
        max_hidden_dim=max_hidden_dim,
    )
    model = TransformerDecoderModel(
        embedding_dim=hidden_dim,
        sequence_length=sequence_length,
        num_heads=num_heads,
        dff=baseline_dff,
        vocab_size=vocab_size,
    )
    model(tf.ones((1, sequence_length), dtype=tf.int32))
    actual_parameters = int(model.count_params())
    actual_error = abs(actual_parameters - target_parameters) / target_parameters
    if actual_error > parameter_tolerance:
        raise RuntimeError(
            "The constructed Transformer did not meet the parameter-matching "
            f"tolerance: {actual_parameters:,} vs {target_parameters:,} parameters."
        )

    return model, {
        "architecture": architecture,
        "parameter_count": actual_parameters,
        "target_parameter_count": target_parameters,
        "parameter_estimate": estimated_parameters,
        "hidden_dim": hidden_dim,
        "dff": baseline_dff,
        "parameter_relative_error": actual_error,
    }


def _run_training(
    model: tf.keras.Model,
    training_smiles: list[str],
    validation_smiles: list[str],
    test_smiles: list[str],
    tokenizer: Any,
    sequence_length: int,
    batch_size: int,
    epochs: int,
    seed: int,
    run_directory: Path,
) -> tuple[dict[str, float], dict[str, float], float]:
    tf.keras.utils.set_random_seed(seed)
    training_dataset = create_dataset(
        training_smiles,
        tokenizer,
        sequence_length,
        batch_size=batch_size,
        seed=seed,
        shuffle=True,
    )
    validation_dataset = create_dataset(
        validation_smiles,
        tokenizer,
        sequence_length,
        batch_size=batch_size,
        shuffle=False,
    )
    test_dataset = create_dataset(
        test_smiles,
        tokenizer,
        sequence_length,
        batch_size=batch_size,
        shuffle=False,
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss=MaskedSparseCategoricalCrossentropy(mask_value=0),
        metrics=[MaskedSparseCategoricalAccuracy(mask_value=0)],
    )
    weights_path = run_directory / "best_model.weights.h5"
    callbacks = [
        ModelCheckpoint(
            filepath=str(weights_path),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    started_at = time.perf_counter()
    history = model.fit(
        training_dataset,
        validation_data=validation_dataset,
        epochs=epochs,
        callbacks=callbacks,
        shuffle=False,
        verbose=2,
    )
    training_seconds = time.perf_counter() - started_at
    if not weights_path.exists():
        raise RuntimeError("Training completed without saving a best-model checkpoint")
    model.load_weights(str(weights_path))

    history_rows = [
        {"epoch": epoch + 1, **{key: float(value[epoch]) for key, value in history.history.items()}}
        for epoch in range(len(history.history.get("loss", [])))
    ]
    _write_csv(run_directory / "training_history.csv", history_rows)

    test_metrics = model.evaluate(test_dataset, return_dict=True, verbose=0)
    return (
        {key: float(value) for key, value in test_metrics.items()},
        {key: float(value[-1]) for key, value in history.history.items()},
        training_seconds,
    )


def _run_one_experiment(
    architecture: str,
    seed: int,
    train_size: int,
    training_pool: list[str],
    validation_smiles: list[str],
    test_smiles: list[str],
    args: argparse.Namespace,
    output_directory: Path,
) -> dict[str, Any]:
    if train_size > len(training_pool):
        raise ValueError(
            f"Requested train size {train_size:,}, but only "
            f"{len(training_pool):,} molecules are available after holdout splitting."
        )
    training_smiles = training_pool[:train_size]
    training_sequence_stats = sequence_statistics(training_smiles, args.max_seq_length)
    validation_sequence_stats = sequence_statistics(validation_smiles, args.max_seq_length)
    test_sequence_stats = sequence_statistics(test_smiles, args.max_seq_length)
    tokenizer, vocab_size, all_tokens = tokenizer_initialize(training_smiles)
    if not all_tokens:
        raise ValueError("Training split produced an empty SELFIES vocabulary")

    run_directory = output_directory / f"seed_{seed}" / f"train_{train_size}" / architecture
    run_directory.mkdir(parents=True, exist_ok=True)
    _write_json(
        run_directory / "tokenizer.json",
        json.loads(tokenizer.to_json()),
    )

    tf.keras.utils.set_random_seed(seed)
    model, model_info = _make_model(
        architecture=architecture,
        sequence_length=args.max_seq_length,
        vocab_size=vocab_size,
        embedding_dim=args.embedding_dim,
        num_heads=args.num_heads,
        dff=args.dff,
        parameter_tolerance=args.parameter_tolerance,
        max_hidden_dim=args.max_hidden_dim,
    )
    test_metrics, final_training_metrics, training_seconds = _run_training(
        model=model,
        training_smiles=training_smiles,
        validation_smiles=validation_smiles,
        test_smiles=test_smiles,
        tokenizer=tokenizer,
        sequence_length=args.max_seq_length,
        batch_size=args.batch_size,
        epochs=args.epochs,
        seed=seed,
        run_directory=run_directory,
    )
    model.save_weights(str(run_directory / "model.weights.h5"))

    tf.keras.utils.set_random_seed(seed)
    generated_texts = generate_drug_batch(
        seed_texts=["<start>"] * args.generation_count,
        model=model,
        tokenizer=tokenizer,
        max_length=args.max_seq_length,
        next_words=args.generation_length,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        end_token_id=tokenizer.word_index.get("<end>"),
        min_length_before_eos=args.min_length_before_eos,
    )
    generated_smiles = decode_generated_text(generated_texts)
    generation_metrics, molecule_rows = evaluate_generated_molecules(
        generated_smiles,
        training_smiles,
    )
    _write_csv(run_directory / "generated_molecules.csv", molecule_rows)

    result: dict[str, Any] = {
        "architecture": architecture,
        "seed": seed,
        "train_size": train_size,
        "validation_size": len(validation_smiles),
        "test_size": len(test_smiles),
        "vocab_size": vocab_size,
        "training_seconds": training_seconds,
        **{f"train_{key}": value for key, value in training_sequence_stats.items()},
        **{f"validation_{key}": value for key, value in validation_sequence_stats.items()},
        **{f"test_{key}": value for key, value in test_sequence_stats.items()},
        "test_loss": test_metrics.get("loss"),
        "test_masked_accuracy": test_metrics.get("masked_accuracy"),
        "final_training_loss": final_training_metrics.get("loss"),
        **model_info,
        **generation_metrics,
    }
    _write_json(run_directory / "metrics.json", result)
    return result


def _aggregate_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for result in results:
        grouped.setdefault((result["architecture"], result["train_size"]), []).append(result)

    aggregate_rows = []
    for (architecture, train_size), runs in sorted(grouped.items()):
        for metric in STUDY_METRICS:
            values = [run[metric] for run in runs if isinstance(run.get(metric), (int, float))]
            aggregate_rows.append(
                {
                    "architecture": architecture,
                    "train_size": train_size,
                    "metric": metric,
                    "run_count": len(values),
                    "mean": statistics.fmean(values) if values else "",
                    "std": statistics.stdev(values) if len(values) > 1 else "",
                }
            )
    return aggregate_rows


def _paired_differences(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}
    for result in results:
        key = (result["seed"], result["train_size"])
        grouped.setdefault(key, {})[result["architecture"]] = result

    differences = []
    for (seed, train_size), models in sorted(grouped.items()):
        if "memory" not in models or "transformer" not in models:
            continue
        for metric in STUDY_METRICS:
            memory_value = models["memory"].get(metric)
            transformer_value = models["transformer"].get(metric)
            if not isinstance(memory_value, (int, float)) or not isinstance(
                transformer_value, (int, float)
            ):
                continue
            differences.append(
                {
                    "seed": seed,
                    "train_size": train_size,
                    "metric": metric,
                    "memory": memory_value,
                    "transformer": transformer_value,
                    "memory_minus_transformer": memory_value - transformer_value,
                }
            )
    return differences


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a reproducible memory-model vs Transformer molecular-generation study."
    )
    parser.add_argument("--data", type=Path, required=True, help="CSV file with a 'smiles' column")
    parser.add_argument("--output-dir", type=Path, default=Path("research_results"))
    parser.add_argument("--train-sizes", type=int, nargs="+", default=[5000, 50000])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--dff", type=int, default=256)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--generation-count", type=int, default=1000)
    parser.add_argument("--generation-length", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.5)
    parser.add_argument("--min-length-before-eos", type=int, default=1)
    parser.add_argument("--parameter-tolerance", type=float, default=0.05)
    parser.add_argument("--max-hidden-dim", type=int, default=2048)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    if args.embedding_dim < 1 or args.num_heads < 1:
        raise ValueError("--embedding-dim and --num-heads must be positive")
    if args.embedding_dim % args.num_heads:
        raise ValueError("--embedding-dim must be divisible by --num-heads")
    if args.dff < 1 or args.max_seq_length < 2:
        raise ValueError("--dff must be positive and --max-seq-length at least two")
    if args.batch_size < 1 or args.epochs < 1 or args.generation_count < 1:
        raise ValueError("batch size, epochs, and generation count must be positive")
    if args.generation_length < 0 or args.generation_length > args.max_seq_length - 1:
        raise ValueError("--generation-length must be between zero and max-seq-length - 1")
    if any(size < 1 for size in args.train_sizes) or not args.seeds:
        raise ValueError("train sizes and seeds must be non-empty positive values")
    if len(set(args.train_sizes)) != len(args.train_sizes):
        raise ValueError("--train-sizes cannot contain duplicates")
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 for seed in args.seeds):
        raise ValueError("--seeds must be unique non-negative integers")
    if args.top_k < 0 or args.repetition_penalty < 0:
        raise ValueError("--top-k and --repetition-penalty cannot be negative")
    if (
        not math.isfinite(args.temperature)
        or args.temperature <= 0
        or not math.isfinite(args.top_p)
        or not 0 < args.top_p <= 1
        or not math.isfinite(args.repetition_penalty)
    ):
        raise ValueError(
            "Sampling values must be finite, with temperature > 0 and top-p in (0, 1]"
        )
    if args.min_length_before_eos < 0:
        raise ValueError("--min-length-before-eos cannot be negative")
    if not 0 <= args.parameter_tolerance < 1:
        raise ValueError("--parameter-tolerance must be in the interval [0, 1)")

    smiles, dataset_report = read_smiles_csv(args.data)
    if len(smiles) < 3:
        raise ValueError("The input file must contain at least three unique valid molecules")
    seed_splits: dict[int, tuple[list[str], list[str], list[str]]] = {}
    for seed in args.seeds:
        split = split_dataset(
            smiles,
            seed=seed,
            validation_fraction=args.validation_fraction,
            test_fraction=args.test_fraction,
        )
        training_pool, validation_smiles, test_smiles = split
        if max(args.train_sizes) > len(training_pool):
            raise ValueError(
                f"The largest requested train size is {max(args.train_sizes):,}, but "
                f"only {len(training_pool):,} molecules remain after validation/test holdouts."
            )
        seed_splits[seed] = split

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(args.output_dir / "dataset_report.json", dataset_report)

    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config.update(
        {
            "architectures": ["memory", "transformer"],
            "split_policy": "canonical deduplication followed by seed-specific train/validation/test split",
            "novelty_denominator": "unique valid generated molecules",
            "connected_rate_denominator": "valid generated molecules",
            "parameter_matching": "Transformer within configured relative parameter-count tolerance",
            "primary_outcomes": ["validity_rate", "connected_rate"],
            "secondary_outcomes": [
                "test_loss",
                "test_masked_accuracy",
                "uniqueness_rate",
                "novelty_rate",
                *PROPERTY_METRICS,
            ],
        }
    )
    _write_json(args.output_dir / "experiment_config.json", config)

    results: list[dict[str, Any]] = []
    for seed in args.seeds:
        training_pool, validation_smiles, test_smiles = seed_splits[seed]
        split_manifest = {
            "seed": seed,
            "training_pool_count": len(training_pool),
            "validation_count": len(validation_smiles),
            "test_count": len(test_smiles),
            "training_pool_sha256": _sha256_lines(training_pool),
            "validation_sha256": _sha256_lines(validation_smiles),
            "test_sha256": _sha256_lines(test_smiles),
        }
        _write_json(args.output_dir / f"seed_{seed}" / "split_manifest.json", split_manifest)
        ordered_pool = list(training_pool)
        random.Random(seed).shuffle(ordered_pool)
        for train_size in args.train_sizes:
            for architecture in ("memory", "transformer"):
                result = _run_one_experiment(
                    architecture=architecture,
                    seed=seed,
                    train_size=train_size,
                    training_pool=ordered_pool,
                    validation_smiles=validation_smiles,
                    test_smiles=test_smiles,
                    args=args,
                    output_directory=args.output_dir,
                )
                results.append(result)
                _write_csv(args.output_dir / "results_by_run.csv", results)
                _write_csv(
                    args.output_dir / "aggregate_metrics.csv",
                    _aggregate_results(results),
                )
                _write_csv(
                    args.output_dir / "paired_differences.csv",
                    _paired_differences(results),
                )


if __name__ == "__main__":
    main()
