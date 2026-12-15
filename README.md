# KoWit-24 — CLPF

Research implementation of wordplay detection in Russian news headlines using the KoWit-24 dataset. This is the first repository development stage: the data preparation module is implemented; standalone model inference and evaluation will be added next.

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

## Repository layout (stage 1)

- `src/kowit_clpf/data.py`: reusable data preparation and original-author baseline reconstruction.
- `scripts/prepare_data.py`: command-line entry point.
- `configs/data.json`: source revisions, expected hashes, and frozen notebook 01 protocol.
- `tests/`: unit tests.
- `notebooks/`: public research notebooks (outputs cleared); their archived original outputs remain private. The notebooks retain their original environment assumptions and are not yet adapted to a unified local run.

## Data and licensing

Original sources: [KoWit-24 on Hugging Face](https://huggingface.co/datasets/Humor-Research/KoWit-24) and [KoWit-24 on GitHub](https://github.com/Humor-Research/KoWit-24). This repository does not distribute corpus files or raw API responses. Check upstream terms before redistributing data or predictions. The code license is not yet selected.
