# KoWit-24 — CLPF

Research implementation of wordplay detection in Russian news headlines using the KoWit-24 dataset.

The repository includes reproducible data preparation, classical machine learning baselines, and research notebooks covering the experimental development and evaluation of the proposed CLPF method.

## Dataset and preparation

The code follows notebook 01 and uses the pinned Hugging Face and GitHub revisions in `configs/data.json`. It removes exact Test duplicates, excludes overlapping Development headlines, preserves original text and identifiers, and separates test inputs from gold labels. Expected sizes: 200 original Development, 199 modeling Development, 2500 Test.

### Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

### Prepare data from the original sources (network required)

```bash
python scripts/prepare_data.py --download
```

### Alternatively, import the private experiment archive

```bash
python scripts/prepare_data.py --archive /path/to/01_data_preparation_outputs.zip
```

Both modes target `work/` by default. Use `--output-dir` to choose another local directory. The archive mode checks the prepared file hashes and the author baseline metrics. The download mode checks raw hashes, pinned source alignment, and the prepared file hashes. It has not yet been executed end-to-end in the repository development environment.

### Tests

```bash
python -m pytest
```

## Classical baselines

The standalone implementation follows the experimental protocols of notebooks 03 and 07. It includes seven headline-based baselines and four context-enhanced variants using headline and lead.

The models use constant predictions, linguistic statistics, word-level TF-IDF, character-level TF-IDF, and logistic regression.

### Development evaluation

```bash
python scripts/run_baselines.py --split development
```

Development evaluation uses five-fold stratified cross-validation with seed 42. Feature extraction and model fitting are performed independently within each fold.

### Test inference

```bash
python scripts/run_baselines.py --split test
```

The models are trained on the complete modeling Development set. Test predictions are generated without loading gold labels.

### Reproducibility checks

```bash
python scripts/run_baselines.py --split development --reference-archive /path/to/03_classical_baselines_outputs.zip
python scripts/run_baselines.py --split test --reference-archive /path/to/07_final_evaluation_outputs.zip
```

The standalone implementation reproduces all 2,189 Development predictions and 27,500 Test predictions from the original experimental artifacts. Results are saved to `work/results/standalone_baselines/`.

## Contrastive demonstration retrieval

CLPF retrieves four labeled demonstrations for each input headline using character-level TF-IDF with `char_wb` n-grams of length 3–5 and cosine similarity.

The retrieval procedure selects two positive and two negative examples, alternating between classes. Duplicate headlines and matching article URLs are excluded.

During Development evaluation, demonstrations are retrieved exclusively from the corresponding training folds. For Test inference, the complete modeling Development set is used as the retrieval pool.

### Development retrieval

```bash
python scripts/run_retrieval.py --split development
```

### Test retrieval

```bash
python scripts/run_retrieval.py --split test
```

### Reproducibility checks

```bash
python scripts/run_retrieval.py --split development --reference-archive /path/to/05_proposed_method_outputs.zip
python scripts/run_retrieval.py --split test --reference-archive /path/to/07_final_evaluation_outputs.zip
```

The standalone implementation reproduces all 796 Development demonstrations and 10,000 Test demonstrations from the original experiments.

Retrieval results are stored locally in `work/results/standalone_retrieval/`.

## Prompt construction

The proposed CLPF method combines linguistic instructions with four contrastively retrieved demonstrations.

Prompt templates are stored separately from the implementation in the `prompts/` directory:

- `contrastive_linguistic_v1.json`: the selected linguistic contrastive prompt.
- `original_simple.json`: the binary classification prompt used by the local fallback model.

The prompt construction module preserves the original message structure, demonstration order, linguistic instructions, and response format.

### Development prompt construction

```bash
python scripts/run_prompting.py --split development
```

### Test prompt construction

```bash
python scripts/run_prompting.py --split test
```

### Reproducibility checks

```bash
python scripts/run_prompting.py --split development --reference-archive /path/to/05_proposed_method_outputs.zip
python scripts/run_prompting.py --split test --reference-archive /path/to/07_final_evaluation_outputs.zip
```

The standalone implementation reproduces all 199 Development prompts, 2,500 Test prompts, and 97 fallback prompts from the original experiments.

Prompt manifests are stored locally in `work/results/standalone_prompting/`. The verification procedure does not require API access or GPU resources.

## Response parsing and validation

The response parsing module converts language model outputs into binary predictions while preserving the original experimental decision rules.

The implementation includes:

- JSON parsing and schema validation.
- Verdict and wordplay mechanism validation.
- Anchor normalization and verification against the input headline.
- Binary response parsing for the baseline and fallback models.
- Blacklist-based fallback routing.

In the selected CLPF configuration, the local fallback model is invoked only when the primary model returns `finish_reason == "blacklist"`.

### Reproducibility checks

```bash
python scripts/run_parsing.py --split development --reference-archive /path/to/05_proposed_method_outputs.zip
python scripts/run_parsing.py --split test --reference-archive /path/to/07_final_evaluation_outputs.zip
```

The standalone implementation reproduces the parsing and validation results for all 5,296 archived model responses.

Parser summaries are stored locally in `work/results/standalone_parsing/`. The verification procedure uses previously generated responses and does not require API access or GPU resources.

## Model inference

The inference module separates archived response verification from live model generation.

The selected CLPF configuration uses:

- GigaChat-3-Ultra as the primary language model.
- Qwen3.5-9B as the local fallback model.
- Blacklist-based fallback routing.

Model identifiers, revisions, decoding parameters, and quantization settings are stored in `configs/inference.json`.

### Archived inference verification

```bash
python scripts/run_inference.py --reference-archive /path/to/07_final_evaluation_outputs.zip
```

The verification procedure checks 2,500 primary responses, 2,500 Extended baseline responses, 97 fallback responses, and the integrity of 5,025 archived cache files.

No API credentials, GPU resources, or new model generations are required.

Verification results are stored locally in `work/results/standalone_inference/`.

### Live inference requirements

Optional dependencies for live inference are provided separately:

- `requirements-gigachat.txt`: GigaChat API dependencies.
- `requirements-qwen.txt`: local Qwen inference dependencies.

The original Qwen configuration requires a CUDA-compatible GPU and 4-bit quantization.

The `.env.example` file documents the environment variables required for GigaChat authentication. Actual credentials must never be committed to the repository.

Archived inference verification has been completed. The standalone live inference backend has not yet been validated through a new end-to-end generation run.

## CLPF pipeline

The standalone CLPF implementation integrates all components of the proposed method into a unified classification pipeline:

1. Character-level TF-IDF representation and contrastive demonstration retrieval.
2. Construction of the linguistic few-shot prompt.
3. Primary inference using GigaChat-3-Ultra.
4. Structured response parsing and validation.
5. Blacklist-based fallback using Qwen3.5-9B.
6. Final binary wordplay prediction.

The fallback model is invoked only when the primary response has `finish_reason == "blacklist"`.

### Archived experiment reproduction

```bash
python scripts/run_clpf.py --reference-archive /path/to/07_final_evaluation_outputs.zip
```

The standalone pipeline reproduces all 2,500 final CLPF predictions from notebook 07, including fallback routing and prediction sources.

| Property | Value |
|---|---:|
| Test samples | 2,500 |
| Fallback samples | 57 |
| Fallback rate | 2.28% |
| Binary response coverage | 98.72% |
| Reference prediction agreement | 100% |

The archived execution mode does not require API credentials, GPU resources, or Test gold labels.

Predictions and reproducibility manifests are stored locally in `work/results/standalone_clpf/archive/`.

### Live inference

The pipeline also implements a live inference mode for classifying new headlines. It requires GigaChat API credentials and a CUDA-compatible environment for the original Qwen fallback configuration.

The standalone live inference mode has not yet been validated through a new end-to-end generation run. Exact agreement with archived model responses is not guaranteed.

## Evaluation

The evaluation module computes classification metrics and statistical comparisons for the frozen Test predictions.

It reproduces the final evaluation for all 17 methods on 2,500 Test samples and verifies the results against the archived experimental artifacts.

The evaluation includes classification metrics, confusion matrix counts, bootstrap confidence intervals, and McNemar tests.

No new model generations are required.

## Experimental artifacts

The repository includes a curated subset of the original experimental outputs: 50 CSV files, 11 JSON files, one JSONL file, and 14 figures.

### Results

| Directory | Contents |
|---|---|
| `results/author_baselines/` | Original-author baseline metrics |
| `results/eda/` | Exploratory data analysis and wordplay statistics |
| `results/classical_baselines/` | Development metrics, context comparisons, evaluation protocol, and cross-validation folds |
| `results/llm/` | LLM benchmark results and prompt strategy comparisons |
| `results/proposed_method/` | CLPF development experiments, method selection, and component comparisons |
| `results/ablation/` | Ablation results and statistical comparisons |
| `results/final_evaluation/` | Test metrics, confidence intervals, paired comparisons, and compact predictions |
| `results/error_analysis/` | Quantitative error analysis, mechanism-level recall, and fallback analysis |
| `results/report/` | Main comparison table and report manifest |
| `figures/` | Figures generated during the original experiments |

The aggregate tables and figures are taken from the original experimental archives. Redundant copies of tables have been omitted, and selected files have been reorganized for easier navigation.

### Development folds

The file `results/classical_baselines/development_folds.csv` contains the original five-fold cross-validation assignment for all 199 modeling Development records.

The assignments are identical in the classical baseline and LLM benchmark archives. The file's SHA-256 checksum matches the value recorded in `results/classical_baselines/environment.json`.

### Compact Test predictions

The file `results/final_evaluation/own_test_predictions.jsonl` contains frozen binary predictions for 2,500 Test records and 15 methods evaluated in this study:

- Seven headline-based classical baselines.
- Four context-enhanced classical baselines.
- GigaChat-3-Ultra Extended.
- GigaChat-3-Ultra Extended with fallback.
- Direct Contrastive.
- CLPF.

Each record contains a task identifier and the corresponding binary predictions. Original news texts, gold labels, author-provided GPT-4o predictions, prompts, and raw model responses are excluded.

The compact predictions preserve the values from the original aligned Test predictions. Full evaluation of all 17 methods additionally requires the original gold labels and author-provided predictions. The compact file is not a direct replacement for the original aligned prediction artifact.

### Protocols and manifests

Selected experimental protocols, environment descriptions, and manifests are included alongside the result tables.

The original manifests have been preserved without modification. Their paths and SHA-256 checksums refer to the original experimental archives rather than the reorganized repository layout. Some referenced files are intentionally not distributed.

The method selection manifest describes the Development stage, whereas the final prediction manifest describes the frozen Test predictions.

The error analysis includes quantitative comparisons and 12 illustrative cases. A comprehensive manual review of all errors was not performed.

### Reproducibility and private archives

The original experiment archives remain private because they contain prepared corpus records, detailed model responses, retrieved demonstrations, and inference caches.

The standalone reproducibility commands documented above use these archives as reference artifacts. The published result tables and compact predictions do not replace the complete archives.

Archived response verification, pipeline reproduction, and statistical evaluation do not require new model generations. Live inference remains subject to the model access and environment requirements described above.

## Repository layout

- `src/kowit_clpf/data.py`: reusable data preparation and original-author baseline reconstruction.
- `scripts/prepare_data.py`: command-line entry point.
- `configs/data.json`: source revisions, expected hashes, and frozen notebook 01 protocol.
- `tests/`: unit tests.
- `notebooks/`: public research notebooks (outputs cleared); their archived original outputs remain private. The notebooks retain their original environment assumptions and are not yet adapted to a unified local run.
- `src/kowit_clpf/baselines.py`: classical machine learning baselines.
- `scripts/run_baselines.py`: standalone Development evaluation and Test inference.
- `src/kowit_clpf/retrieval.py`: contrastive demonstration retrieval.
- `scripts/run_retrieval.py`: standalone retrieval and reproducibility checks.
- `src/kowit_clpf/prompting.py`: construction of primary and fallback model prompts.
- `scripts/run_prompting.py`: prompt construction and reproducibility checks.
- `prompts/`: original prompt templates used by the selected method.
- `src/kowit_clpf/parsing.py`: response parsing, validation, and fallback routing.
- `scripts/run_parsing.py`: parser verification using archived model responses.
- `src/kowit_clpf/inference.py`: archived and live model inference backends.
- `scripts/run_inference.py`: archived inference verification.
- `configs/inference.json`: frozen model and generation settings.
- `requirements-gigachat.txt`: optional GigaChat dependencies.
- `requirements-qwen.txt`: optional Qwen dependencies.
- `.env.example`: environment variable template without credentials.
- `src/kowit_clpf/clpf.py`: end-to-end implementation of the proposed CLPF method.
- `scripts/run_clpf.py`: standalone CLPF execution and archived prediction verification.
- `src/kowit_clpf/evaluation.py`: classification metrics and statistical analysis.
- `scripts/evaluate.py`: standalone evaluation and archived result verification.
- `tests/test_evaluation.py`: evaluation module tests.
- `results/`: selected experimental results, protocols, manifests, and compact Test predictions.
- `figures/`: figures from the original experiments.

## Data and licensing

Original sources: [KoWit-24 on Hugging Face](https://huggingface.co/datasets/Humor-Research/KoWit-24) and [KoWit-24 on GitHub](https://github.com/Humor-Research/KoWit-24). This repository does not distribute corpus files, gold labels, author-provided predictions, or raw API responses. The included experimental artifacts are limited to aggregate results, figures, selected protocols and manifests, fold assignments, and compact predictions generated in this study. Check upstream dataset and model terms before redistributing data or predictions. The code license is not yet selected.
