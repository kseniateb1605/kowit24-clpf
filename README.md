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

## Data and licensing

Original sources: [KoWit-24 on Hugging Face](https://huggingface.co/datasets/Humor-Research/KoWit-24) and [KoWit-24 on GitHub](https://github.com/Humor-Research/KoWit-24). This repository does not distribute corpus files or raw API responses. Check upstream terms before redistributing data or predictions. The code license is not yet selected.
