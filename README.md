# CLPF — Wordplay Detection in Russian News Headlines

**Contrastive Linguistic Prompting with Fallback (CLPF)** is a research method for detecting wordplay in Russian news headlines using large language models, contrastive in-context demonstrations, and linguistic knowledge.

On the [KoWit-24](https://aclanthology.org/2025.ranlp-1.15/) benchmark, CLPF achieves **F1 = 0.753329**, the highest observed F1 among 17 evaluated configurations, compared with **0.750945** for the GPT-4o Extended author baseline.

![Python 3.11–3.13](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13-3776AB?logo=python&logoColor=white)
![F1 0.753329](https://img.shields.io/badge/Test%20F1-0.753329-207C68)
![49 tests](https://img.shields.io/badge/Automated%20tests-49-207C68)
![76 artifacts](https://img.shields.io/badge/Verified%20artifacts-76-207C68)

[Results](#results) · [Method](#proposed-method) · [Experimental protocol](#experimental-protocol) · [Quick start](#quick-start) · [Research notebooks](#research-notebooks) · [Repository structure](#repository-structure)

## Results

The primary evaluation metric is binary F1 for the wordplay class. All methods are evaluated on the same 2,500 Test records.

| Method | Accuracy | Precision | Recall | F1 | Macro F1 |
|---|---:|---:|---:|---:|---:|
| **CLPF (ours)** | **0.7184** | 0.6665 | 0.8662 | **0.753329** | **0.7126** |
| GPT-4o Extended (authors) | 0.7100 | 0.6545 | 0.8807 | 0.750945 | 0.7019 |
| Ultra Extended + Fallback | 0.6944 | 0.6323 | **0.9186** | 0.749014 | 0.6792 |
| Direct Contrastive | 0.7168 | **0.6696** | 0.8477 | 0.748222 | 0.7123 |
| Ultra Extended | 0.6904 | 0.6352 | 0.8840 | 0.739218 | 0.6792 |
| GPT-4o Simple (authors) | 0.6572 | 0.6178 | 0.8114 | 0.701498 | 0.6495 |

Bold metric values indicate the highest value in each column among the six LLM configurations shown.

Compared with GPT-4o Extended, CLPF improves observed F1 by **0.238 percentage points**, accuracy by **0.84 percentage points**, and macro F1 by **1.07 percentage points**. It produces 39 fewer false positives and 21 more correct classifications overall, with a corresponding precision–recall trade-off.

| Confusion matrix count | GPT-4o Extended | CLPF |
|---|---:|---:|
| True negatives | 682 | 721 |
| False positives | 577 | 538 |
| False negatives | 148 | 166 |
| True positives | 1,093 | 1,075 |

### Statistical comparison

The paired stratified bootstrap uses 10,000 resamples, seed 42 and 95% percentile confidence intervals. The exact two-sided McNemar test assesses differences in classification correctness (accuracy), rather than F1.

| Comparison | Δ F1 (pp) | 95% CI (pp) | McNemar p |
|---|---:|---:|---:|
| CLPF vs. GPT-4o Extended | +0.238 | [−1.245, +1.744] | 0.381843 |
| CLPF vs. Ultra Extended + Fallback | +0.431 | [−0.800, +1.641] | 0.002239 |
| Direct Contrastive vs. Ultra Extended | +0.900 | [−0.407, +2.184] | 0.000943 |
| Fallback contribution to CLPF | +0.511 | [+0.045, +0.989] | 0.643969 |
| Fallback contribution to Ultra Extended | +0.980 | [+0.382, +1.609] | 0.301872 |

CLPF reaches the performance level of the strong GPT-4o Extended reference, with a positive observed F1 difference. Statistical superiority over that reference is not established. The component comparisons provide additional exploratory evidence for the contribution of fallback routing; their intervals are not adjusted for multiple comparisons.

Full results: [all 17 configurations](results/final_evaluation/final_test_metrics.csv) · [paired comparisons](results/final_evaluation/test_paired_comparison.csv) · [individual F1 intervals](results/final_evaluation/individual_f1_intervals.csv).

## Proposed method

Wordplay often relies on the interaction between a headline's surface form, its context and recognizable linguistic patterns. CLPF combines these sources of information in a single inference pipeline, without fine-tuning model weights.

<p align="center">
  <img src="docs/clpf_pipeline.svg" alt="CLPF pipeline: contrastive retrieval, linguistic prompting, GigaChat inference, conditional Qwen fallback and binary classification" width="620">
</p>

The method integrates four components:

1. **Contrastive demonstration retrieval.** Character-level TF-IDF (`char_wb`, 3–5 grams) and cosine similarity select two positive and two negative demonstrations. Examples are interleaved by class; matching headlines and article URLs are excluded.
2. **Linguistic prompting.** The headline, news lead and retrieved demonstrations are combined with instructions covering eight wordplay mechanisms: polysemy, homonymy, phonetic similarity, collocation, idiom, reference, nonce word and oxymoron.
3. **Structured response processing.** GigaChat-3-Ultra returns a linguistic verdict, anchor, mechanism and explanation. The parser normalizes and validates the response, including the anchor against the headline, before producing a binary decision.
4. **Conditional fallback.** When the primary model returns `finish_reason == "blacklist"`, Qwen3.5-9B performs binary classification using the Original Simple prompt. Its response is parsed separately. Both branches produce the same binary output: wordplay or no wordplay.

The research contribution is the integration and experimental assessment of these components for wordplay detection. The quantitative target is binary detection; the linguistic fields support structured decisions and qualitative interpretation.

Implementation: [pipeline](src/kowit_clpf/clpf.py) · [retrieval](src/kowit_clpf/retrieval.py) · [prompting](src/kowit_clpf/prompting.py) · [parsing](src/kowit_clpf/parsing.py) · [model settings](configs/inference.json).

## Experimental protocol

The study uses KoWit-24 by Baranov et al. (RANLP 2025), a Russian news headline dataset with contextual information and fine-grained wordplay annotations.

| Split | Records | No wordplay | Wordplay |
|---|---:|---:|---:|
| Development (full) | 200 | 101 | 99 |
| Development (modeling) | 199 | 100 | 99 |
| Test | 2,500 | 1,259 | 1,241 |

Data preparation pins source revisions, removes two exact Test duplicates and excludes one overlapping Development headline. Original identifiers and text are preserved. Test inputs and gold labels are stored separately.

Development experiments use five-fold stratified cross-validation with seed 42. Feature fitting and demonstration retrieval use the corresponding training folds. The selected CLPF configuration is recorded in [selected_method.json](results/proposed_method/selected_method.json); Test retrieval uses the complete modeling Development set.

The experimental design covers:

- **Classical baselines:** seven headline-based and four headline-plus-lead configurations, including constant classifiers, logistic regression, linguistic statistics and word/character TF-IDF.
- **LLM benchmark:** five models evaluated with two prompt strategies on Development: T-lite-it-2.1, Qwen3-8B, Qwen3.5-9B, GigaChat-2-Max and GigaChat-3-Ultra.
- **Method development and ablation:** linguistic instructions, contrastive demonstrations, response normalization, verification strategies and conditional fallback.
- **Final evaluation:** eleven classical and six LLM configurations, including the two reconstructed author baselines.

The evaluation assigns unresolved binary decisions to class 0 under the recorded protocol and includes every Test object. Coverage measures the availability of a valid binary response, separately from classification accuracy.

Sources and preprocessing: [data configuration](configs/data.json) · [Development folds](results/classical_baselines/development_folds.csv) · [statistical protocol](results/final_evaluation/statistical_evaluation_config.json).

### Component analysis

On Development, CLPF attains F1 = **0.756522**, compared with 0.706827 for Original Simple with GigaChat-3-Ultra (+4.97 pp). The ablation study isolates the effects of the selected components through paired comparisons.

| Development configuration | F1 |
|---|---:|
| Original Simple | 0.706827 |
| Direct Linguistic | 0.733624 |
| Linguistic + Fallback | 0.746781 |
| Direct Contrastive | 0.743363 |
| CLPF | **0.756522** |

<p align="center">
  <img src="figures/ablation_f1.png" alt="Development ablation study F1 scores" width="760">
</p>

Response normalization improves CLPF's Development F1 from 0.723982 to 0.756522 on the same generated responses. The corresponding bootstrap interval for the gain is [+0.455, +6.583] percentage points. On Test, conditional fallback increases F1 from 0.748222 to 0.753329, routing only 57 of 2,500 inputs (2.28%) to Qwen3.5-9B. CLPF's binary response coverage is 98.72%.

Details: [ablation summary](results/ablation/ablation_summary.csv) · [component contributions](results/ablation/component_impact.csv) · [normalization analysis](results/ablation/normalization_impact.csv).

### Error analysis

The analysis combines paired error transitions, mechanism-specific detection recall, fallback routing, retrieval similarity and qualitative case studies. Compared with GPT-4o Extended, CLPF corrects 272 misclassified records and changes 251 correct decisions into errors, giving a net gain of 21 correct predictions. The mechanism analysis evaluates binary detection within annotated linguistic categories.

<p align="center">
  <img src="figures/mechanism_recall.png" alt="Wordplay detection recall by linguistic mechanism" width="760">
</p>

Details: [paired errors](results/error_analysis/paired_error_changes.csv) · [mechanism recall](results/error_analysis/mechanism_recall.csv) · [fallback analysis](results/error_analysis/fallback_analysis.csv) · [retrieval analysis](results/error_analysis/retrieval_analysis.csv).

## Quick start

Run the following commands from the root of a local repository checkout. Python 3.11–3.13 is supported by the package configuration. The shell examples use macOS/Linux syntax.

### 1. Install

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

### 2. Verify the repository

```bash
python -m pip check
python scripts/verify_artifacts.py
python -m pytest -q
```

The integrity manifest covers 76 experimental files (50 CSV, 11 JSON, one JSONL and 14 PNG). The automated tests cover the core implementation and artifact verification. GitHub Actions is configured to execute these checks on Ubuntu for Python 3.11, 3.12 and 3.13.

### 3. Reproduce the final evaluation

The compact evaluation workflow downloads the pinned upstream data and author predictions, aligns them with the included predictions, and recalculates classification metrics and statistical comparisons for all 17 configurations. No GPU, LLM API credentials or private experiment archives are required.

```bash
python scripts/prepare_data.py --download
python scripts/evaluate.py --compact
```

Network access is required for data preparation. Both commands use `work/` by default. The evaluation writes the following files to `work/results/standalone_evaluation_compact/`:

- `test_metrics.csv`
- `main_comparison.csv`
- `statistical_comparison.csv`
- `individual_f1_intervals.csv`
- `manifest.json`

The implementation checks the recalculated classification and statistical columns against the repository tables with absolute tolerance `1e-12`. Coverage and response-status statistics are provided in the original result tables; compact evaluation uses binary predictions and does not recompute those fields.

To use a different local working directory, pass the same path to both commands:

```bash
python scripts/prepare_data.py --download --output-dir work/reproduction
python scripts/evaluate.py --compact --work-dir work/reproduction
```

### 4. Explore individual pipeline stages

After data preparation:

```bash
python scripts/run_baselines.py --split development
python scripts/run_baselines.py --split test
python scripts/run_retrieval.py --split development
python scripts/run_retrieval.py --split test
python scripts/run_prompting.py --split development
python scripts/run_prompting.py --split test
```

These stages operate on the prepared data and write their outputs under `work/results/`. Test inference uses the input records without loading gold labels for classification.

### Archived and live inference

The pipeline supports archived response replay and live generation as separate execution modes. With access to the original experiment archive, the complete CLPF inference pipeline can be verified against its saved predictions:

```bash
python scripts/run_clpf.py --reference-archive /path/to/07_final_evaluation_outputs.zip
```

Archive replay verifies the 2,500 CLPF predictions, fallback routing and prediction sources. For new model generation, the optional dependency files are `requirements-gigachat.txt` and `requirements-qwen.txt`. Live inference uses GigaChat credentials and a CUDA-compatible GPU for the configured 4-bit Qwen backend. Authentication variables are documented in `.env.example`; credentials belong in the local environment.

Model IDs, revisions, generation parameters and quantization settings are recorded in [configs/inference.json](configs/inference.json). Saved-prediction evaluation and live generation are distinct reproducibility tasks.

## Research notebooks

The nine notebooks document the research in execution order. The inference notebooks follow the Kaggle research environment; the standalone scripts provide the local command-line workflow described above. Notebook dependencies can be installed with `python -m pip install -e '.[dev,notebooks]'`.

| Notebook | Research stage |
|---|---|
| [01 — Data Preparation](notebooks/01_data_preparation.ipynb) | Source validation, preprocessing, annotation checks and author baseline reconstruction |
| [02 — Exploratory Data Analysis](notebooks/02_eda.ipynb) | Class distribution, linguistic mechanisms, headline features and context statistics |
| [03 — Classical Baselines](notebooks/03_classical_baselines.ipynb) | Cross-validated classifiers and context comparison |
| [04 — LLM Benchmark](notebooks/04_llm_benchmark.ipynb) | Model and prompt strategy comparison |
| [05 — Proposed Method](notebooks/05_proposed_method.ipynb) | CLPF design, retrieval, structured responses and configuration selection |
| [06 — Ablation Study](notebooks/06_ablation_study.ipynb) | Component contributions and normalization |
| [07 — Final Evaluation](notebooks/07_final_evaluation.ipynb) | Test metrics and paired statistical comparisons |
| [08 — Error Analysis](notebooks/08_error_analysis.ipynb) | Quantitative and qualitative analysis of predictions |
| [09 — Report and Repository](notebooks/09_report_and_repository.ipynb) | Synthesis of experimental results and research conclusions |

## Repository structure

```text
kowit24-clpf/
├── .github/workflows/   # Continuous integration
├── configs/            # Data, inference and artifact specifications
├── docs/               # CLPF architecture diagram
├── figures/            # Experimental visualizations
├── notebooks/          # Nine research notebooks
├── prompts/            # Primary and fallback prompt templates
├── results/            # Experimental tables and compact predictions
├── scripts/            # Command-line workflows
├── src/kowit_clpf/     # Reusable implementation
├── tests/              # Automated tests
└── pyproject.toml      # Package and dependency configuration
```

### Experimental artifacts

| Directory | Contents |
|---|---|
| [author_baselines](results/author_baselines/) | Reconstructed GPT-4o baseline metrics |
| [eda](results/eda/) | Dataset and linguistic statistics |
| [classical_baselines](results/classical_baselines/) | Classical metrics, context comparisons and fold assignments |
| [llm](results/llm/) | LLM and prompt benchmark tables |
| [proposed_method](results/proposed_method/) | CLPF development and configuration selection |
| [ablation](results/ablation/) | Component and normalization comparisons |
| [final_evaluation](results/final_evaluation/) | Test metrics, statistical analysis and compact predictions |
| [error_analysis](results/error_analysis/) | Error transitions, linguistic recall and routing analysis |
| [report](results/report/) | Main comparison and report manifest |

The compact prediction file [`own_test_predictions.jsonl`](results/final_evaluation/own_test_predictions.jsonl) contains task identifiers and binary predictions for 15 configurations implemented in the study. Gold labels and the two author prediction sets are obtained from the pinned upstream sources during data preparation. The repository-wide integrity manifest [`configs/artifacts.json`](configs/artifacts.json) records file paths, sizes and SHA-256 checksums for the curated results and figures. Original experiment manifests document the corresponding source archives.

## References and data access

Baranov, A., Palatkina, A., Makovka, Y., & Braslavski, P. (2025). [KoWit-24: A Richly Annotated Dataset of Wordplay in News Headlines](https://aclanthology.org/2025.ranlp-1.15/). In *Proceedings of the 15th International Conference on Recent Advances in Natural Language Processing*, pp. 125–132.

Upstream resources: [Hugging Face dataset](https://huggingface.co/datasets/Humor-Research/KoWit-24) · [dataset repository](https://github.com/Humor-Research/KoWit-24).

Corpus files, full inference caches and raw API responses are maintained separately from the curated repository artifacts. Use the dataset and model resources in accordance with their respective terms.
