# Memory-Augmented Attention Model for Molecular Generation

An end-to-end machine learning system for *de novo* molecular generation. This project features a custom memory-augmented attention-based Transformer architecture (Titans-variant), vectorized nucleus sampling, and an offline evaluation suite using RDKit and MolScore to benchmark pharmacokinetic viability and structural toxicity.

## Datasets & Training Constraints

The pipeline is designed to interface with a unified chemical space combining three major databases:
* **ZINC:** Commercially available compounds for baseline structural syntax.
* **ChEMBL:** Manually curated bioactive molecules for drug-like properties.
* **MOSES:** Benchmark dataset for molecular generative distribution.

### Data & Compute Disclaimer
To optimize for rapid architectural iteration and pipeline testing, the model was trained on a highly constrained subset of **50,000 molecules** from the merged datasets. The generated metrics below reflect the expected underfitting of topological macrocycles at this data scale. The primary objective of this project was validating the end-to-end MLOps evaluation infrastructure, not optimizing final chemical weights.

## System Architecture

The pipeline strictly separates inference generation from offline evaluation to mimic production environments.

* **Molecular Representation:** Utilizes SELFIES tokenization to mathematically guarantee syntactic validity during autoregressive generation.
* **Inference Engine:** Custom Transformer decoder with vectorized Top-K/Top-P (nucleus) sampling. Incorporates dynamic sequence-level repetition penalties to prevent mode collapse.
* **Quality & Toxicity Assessor:** Implements MolScore for physicochemical properties (QED, TPSA, SA Score) and native RDKit structural catalogs to filter out Pan Assay Interference Compounds (PAINS) and reactive toxophores.

## Results & Benchmarks

Metrics below represent a generated batch of 1,000 *de novo* candidates from the 50k trained model.

### Pharmacokinetics & Toxicity (MolScore & RDKit)

| Metric | Score | Target Threshold | Description |
| :--- | :--- | :--- | :--- |
| **QED** | 0.4092 | > 0.60 | Quantitative Estimate of Druglikeness |
| **SA Score** | 4.4460 | < 4.00 | Synthetic Accessibility (Lower is easier to synthesize) |
| **TPSA** | 28.1192 | 40 - 140 | Topological Polar Surface Area (Permeability) |
| **PAINS Alert Rate** | 0.10% | < 5.0% | Pan Assay Interference (Structural Toxicity) |

### Top Generated Candidates
After passing through the native RDKit PAINS toxicity filters, the highest-ranking molecules by QED demonstrate the model's ability to integrate heteroatoms (Nitrogen, Sulfur) into stable structures:

| SMILES | QED | SA Score | TPSA |
| :--- | :--- | :--- | :--- |
| `C=CSC.NC` | 0.5395 | 3.6452 | 26.02 |
| `NC=CSC` | 0.5134 | 4.6181 | 26.02 |
| `C=CSN.C` | 0.4931 | 4.9176 | 26.02 |
| `C=COC.N` | 0.4712 | 3.5038 | 44.23 |

*(Note: Early-stage training on the 50k subset indicates topological fragmentation, with the model frequently predicting disconnected sub-structures separated by fragment tokens. Further scale is required for contiguous macrocycles.)*

## Engineering Challenges & Solutions

* **Mitigating Cumulene Mode Collapse:** During initial generation batches, the model fell into a local minimum, producing infinite, highly unstable cumulene chains (`C=C=C=C`). This was resolved by implementing a vectorized, additive repetition penalty in the logits sampling function and tightening the `top_k` threshold to account for the small SELFIES vocabulary size.
* **Dynamic Column Resolution:** MolScore automatically prefixes its output keys depending on the chosen descriptor preset block, which creates brittle dependencies during dataframe parsing. Developed a dynamic column resolution step using list comprehensions to auto-locate metrics columns, protecting the pipeline from upstream naming changes.

