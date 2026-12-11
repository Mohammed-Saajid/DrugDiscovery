# Design and Evaluation of a Memory-Augmented Transformer for De Novo Molecular Generation: A Comparative Study Using the MOSES Dataset

An end-to-end machine learning system for *de novo* molecular generation. This project features a custom memory-augmented attention-based Transformer architecture (Titans-variant), vectorized nucleus sampling, and offline molecular evaluation with RDKit.

## Dataset & Training Constraints

The reported experiment uses the MOSES molecular-generation benchmark. Each model is trained on a 5,000-molecule subset, with separate validation and test holdouts. ZINC and ChEMBL are possible data sources for future experiments; they are not part of the results reported here.

This is a small, exploratory comparison intended to evaluate the training and molecular-generation pipeline. Calculated molecular descriptors do not establish biological activity, safety, or drug efficacy.

## System Architecture

The pipeline strictly separates inference generation from offline evaluation to mimic production environments.

* **Molecular Representation:** Utilizes SELFIES tokenization to mathematically guarantee syntactic validity during autoregressive generation.
* **Inference Engine:** Custom Transformer decoder with vectorized Top-K/Top-P (nucleus) sampling. Incorporates dynamic sequence-level repetition penalties to prevent mode collapse.
* **Molecular Evaluation:** Calculates QED, TPSA, and SA score, and reports structural alerts from the RDKit PAINS catalog.

## Results: 5K Training-Data Comparison

The memory-augmented model and parameter-matched Transformer were compared using 5,000 training molecules, three random seeds, and 1,000 generated molecules per run. The table reports mean ± standard deviation across the three runs. For property metrics, values are means over valid generated molecules; lower SA scores are generally preferable.

| Metric | Memory model | Transformer |
| :--- | ---: | ---: |
| Held-out test loss ↓ | **1.212 ± 0.011** | 1.270 ± 0.003 |
| Held-out masked accuracy ↑ | **59.65% ± 0.32%** | 58.09% ± 0.10% |
| Validity rate ↑ | 100.00% ± 0.00% | 100.00% ± 0.00% |
| Connected rate ↑ | 100.00% ± 0.00% | 100.00% ± 0.00% |
| Uniqueness rate ↑ | **99.40% ± 0.10%** | 99.03% ± 0.50% |
| Novelty rate ↑ | 100.00% ± 0.00% | 100.00% ± 0.00% |
| Mean QED ↑ | 0.546 ± 0.007 | 0.545 ± 0.006 |
| Mean SA score ↓ | **4.131 ± 0.115** | 4.355 ± 0.054 |
| Mean TPSA | 57.80 ± 0.50 | 55.99 ± 1.40 |
| PAINS alert rate ↓ | **1.13% ± 0.21%** | 1.53% ± 0.21% |

Both models achieved 100% validity and connectedness, so these primary generation outcomes were tied in this experiment. The memory model had lower test loss and higher masked accuracy, alongside small advantages in uniqueness, SA score, and PAINS alert rate. QED was nearly identical; TPSA is reported descriptively and has no universally preferable direction.

These are exploratory results from only three seeds, with no significance testing. The novelty rate is measured against each run's training subset, not against the entire MOSES dataset. The results provide preliminary evidence about this implementation and setup, not proof that memory-based models are generally superior or that generated molecules are viable drugs.

## Engineering Challenges & Solutions

* **Mitigating Cumulene Mode Collapse:** During initial generation batches, the model fell into a local minimum, producing infinite, highly unstable cumulene chains (`C=C=C=C`). This was resolved by implementing a vectorized, additive repetition penalty in the logits sampling function and tightening the `top_k` threshold to account for the small SELFIES vocabulary size.
* **Dynamic Column Resolution:** MolScore automatically prefixes its output keys depending on the chosen descriptor preset block, which creates brittle dependencies during dataframe parsing. Developed a dynamic column resolution step using list comprehensions to auto-locate metrics columns, protecting the pipeline from upstream naming changes.

## Reproducible Research Study

The project is evaluated as a controlled comparison between the existing memory-augmented model and a standard causal Transformer decoder. The research question is:

> Under the same SELFIES data, training procedure, and generation settings, does the memory-augmented model improve molecular-generation quality when training data is limited?

The Transformer baseline is sized to stay within 5% of the memory model's trainable parameter count. The experiment canonicalizes and deduplicates molecules before creating seed-specific training, validation, and held-out test splits. It evaluates held-out token prediction and generated-molecule validity, connectedness, uniqueness, novelty, QED, SA score, TPSA, and PAINS alerts. Novelty is measured against the training set; connectedness and property metrics are calculated over valid generated molecules.

Validity and connectedness are the primary outcomes; the remaining metrics are secondary. The output includes paired per-seed model differences, but does not calculate significance tests. Interpret the three-seed results as an exploratory comparison, not proof of general superiority.

### Run the MOSES 5K study

From the `DrugDiscovery` directory, run the comparison using only a 5,000-molecule training subset:

```bash
uv sync --group dev
uv run --group dev python -m src.research \
  --data /path/to/molecules.csv \
  --output-dir research_results_moses_5k \
  --train-sizes 5000 \
  --seeds 42 43 44
```

The CSV must contain a `smiles` column and at least 6,250 unique, valid, SELFIES-tokenizable molecules: 10% each are held out for validation and test, leaving at least 5,000 for training. If you have an existing MOSES sample CSV, use its path for `--data`. The runner's default training size is now 5,000, so `--train-sizes 5000` is optional. This is a reduced-data comparison, not the official MOSES benchmark split.

Install the research dependencies, then run from this directory:

```bash
uv sync --group dev
uv run --group dev python -m src.research --data /path/to/molecules.csv
```

The CSV must contain a `smiles` column. By default, the runner compares the two architectures using 5,000 training molecules across seeds 42, 43, and 44. The input must also contain enough additional unique molecules for validation and test holdouts; reduce `--train-sizes` if the dataset is smaller. A smaller run can be used to verify the workflow:

```bash
uv run --group dev python -m src.research \
  --data /path/to/molecules.csv \
  --output-dir research_smoke_test \
  --train-sizes 1000 \
  --seeds 42 \
  --epochs 1 \
  --generation-count 20 \
  --generation-length 32 \
  --max-seq-length 64
```

Results are written under the output directory, including per-run checkpoints, generation CSVs, training histories, split hashes, per-run metrics, `results_by_run.csv`, `aggregate_metrics.csv`, and `paired_differences.csv`. The experiment reports model parameter counts and runtime as well as quality metrics; parameter matching does not imply equal FLOPs or wall-clock cost.

The model in this repository is a custom memory-augmented attention model, not a reproduction of canonical Titans, and the experiment is not a claim of first-ever memory-based molecular generation. Results support conclusions about this implementation and protocol only; generated structures and calculated descriptors do not establish biological activity, safety, or drug efficacy.

