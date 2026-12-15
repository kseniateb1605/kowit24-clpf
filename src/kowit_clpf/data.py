"""Data preparation for the frozen protocol in notebook 01."""
import ast
import hashlib
import json
from io import BytesIO
from pathlib import Path
from urllib.parse import quote
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

COLUMNS = ['annotations', 'summary', 'is_wordplay', 'date', 'article_url', 'headline', 'lead', 'article_authors']
INPUT_COLUMNS = ['task_id', 'headline', 'lead', 'summary', 'article_url']
TARGET_COLUMNS = ['task_id', 'is_wordplay', 'annotations']
WORDPLAY_TYPES = {'Polysemy', 'Homonymy', 'Phonetic similarity', 'Collocation', 'Idiom', 'Reference', 'Nonce word', 'Oxymoron'}
ANNOTATION_FIELDS = {'headline_substring', 'start_index', 'end_index', 'wordplay_type', 'reference_string', 'reference_url'}
AUTHOR_FILES = {'GPT-4o Simple': 'wordplay_detection_gpt_4o_predictions.json', 'GPT-4o Extended': 'wordplay_detection_gpt_4o_predictions_extended.json'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def normalize_whitespace(text):
    return ' '.join(str(text).split())


def normalize_headline(text):
    return normalize_whitespace(str(text).casefold())


def validate_labels(frame):
    labels = frame['is_wordplay'].str.strip().str.lower()
    require(labels.isin(['true', 'false']).all(), 'Unexpected binary labels')
    return labels.map({'true': 1, 'false': 0}).astype(int)


def parse_annotations(value):
    if not isinstance(value, str):
        raise TypeError('Annotations must be a string')
    value = value.strip()
    if not value:
        return []
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return ast.literal_eval(value)


def flatten_annotations(value):
    if isinstance(value, dict):
        return [value]
    if isinstance(value, (list, tuple)):
        return [annotation for item in value for annotation in flatten_annotations(item)]
    if value is None:
        return []
    raise TypeError('Unexpected annotation structure')


def prepare_split(raw, remove_duplicates=False):
    frame = raw.copy()
    if remove_duplicates:
        frame = frame.drop_duplicates(keep='first').copy()
    frame.insert(0, 'source_row_id', frame.index.to_numpy())
    frame = frame.reset_index(drop=True)
    frame.insert(0, 'task_id', np.arange(len(frame)))
    frame['is_wordplay'] = validate_labels(frame)
    return frame


def prepare_datasets(dev_raw, test_raw):
    """Preserve the source order/text, remove exact Test duplicates and overlapping Dev headlines."""
    for frame in (dev_raw, test_raw):
        require(set(frame.columns) == set(COLUMNS), 'Unexpected dataset columns')
    dev = prepare_split(dev_raw)
    test = prepare_split(test_raw, remove_duplicates=True)
    dev['annotations_parsed'] = dev.annotations.map(parse_annotations)
    dev['annotations_flat'] = dev.annotations_parsed.map(flatten_annotations)
    dev['wordplay_types'] = dev.annotations_flat.map(lambda items: sorted({a['wordplay_type'] for a in items if a.get('wordplay_type')}))
    dev['n_annotations'] = dev.annotations_flat.map(len)
    dev['n_wordplay_types'] = dev.wordplay_types.map(len)
    require(dev.n_annotations.gt(0).eq(dev.is_wordplay.eq(1)).all(), 'Annotation/label disagreement')
    for row in dev.itertuples(index=False):
        for annotation in row.annotations_flat:
            require(ANNOTATION_FIELDS <= annotation.keys(), 'Missing annotation fields')
            require(annotation['wordplay_type'] in WORDPLAY_TYPES, 'Unknown wordplay type')
            span = normalize_whitespace(annotation['headline_substring'])
            start, end = int(annotation['start_index']), int(annotation['end_index'])
            require(bool(span) and 0 <= start < end <= len(row.headline) and normalize_whitespace(row.headline[start:end]) == span, 'Invalid annotation span')
    shared = (set(dev.headline.map(normalize_headline)) & set(test.headline.map(normalize_headline))) - {''}
    model = dev.loc[~dev.headline.map(normalize_headline).isin(shared)].copy().reset_index(drop=True)
    return {'dev_full': dev, 'dev_model': model, 'test_inputs': test[INPUT_COLUMNS].copy(), 'test_gold': test[TARGET_COLUMNS].copy()}


def author_baseline(predictions, gold, name):
    """Apply the authors' original yes/no rule, not the CLPF parser."""
    frame = predictions.copy()
    frame['task_id'] = frame.task_id.astype(int)
    frame = frame.sort_values('task_id').reset_index(drop=True)
    require(frame.task_id.is_unique and frame.task_id.tolist() == gold.task_id.tolist(), 'Author prediction IDs do not align')
    require(frame.gpt4o_yes_no.notna().all(), 'Missing author response')
    normalized = frame.gpt4o_yes_no.astype(str).str.lower().str.replace('.', '', regex=False)
    y = gold.is_wordplay.to_numpy()
    pred = normalized.str.contains('да', regex=False).astype(int).to_numpy()
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    metrics = {'Model': name, 'N': len(y), 'Unknown': int(normalized.eq('не знаю').sum()), 'Accuracy': accuracy_score(y, pred), 'Precision': precision_score(y, pred, zero_division=0), 'Recall': recall_score(y, pred, zero_division=0), 'F1': f1_score(y, pred, zero_division=0), 'Macro F1': f1_score(y, pred, average='macro', zero_division=0), 'TN': int(tn), 'FP': int(fp), 'FN': int(fn), 'TP': int(tp)}
    return metrics, pd.DataFrame({'task_id': frame.task_id, 'y_true': y, 'y_pred': pred})


def verify_prepared(data, config):
    for name, expected in config['experimental_protocol']['prepared_files'].items():
        path = f'data/prepared/{name}.jsonl'
        require(sha256(data[path]) == expected['sha256'], f'SHA-256 mismatch: {path}')
        require(len(data[path].splitlines()) == expected['samples'], f'Sample count mismatch: {path}')


def write_files(files, output_dir):
    root = Path(output_dir)
    for name, payload in files.items():
        path = root / name
        if path.exists() and path.read_bytes() != payload:
            raise FileExistsError(f'Refusing to overwrite different file: {path}')
    for name, payload in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)


def import_archive(archive_path, output_dir, config):
    """Import the existing notebook 01 output without network access or arbitrary extraction."""
    names = [f'data/prepared/{name}.jsonl' for name in config['experimental_protocol']['prepared_files']]
    names += ['data/dataset_manifest.json', 'data/experimental_protocol.json', 'results/author_baseline_metrics.csv', 'results/author_baselines/gpt_4o_simple.csv', 'results/author_baselines/gpt_4o_extended.csv']
    with ZipFile(archive_path) as archive:
        require(archive.testzip() is None, 'Damaged archive')
        require(len(archive.namelist()) == len(set(archive.namelist())), 'Duplicate ZIP entries')
        files = {name: archive.read(name) for name in names}
    verify_prepared(files, config)
    require(json.loads(files['data/dataset_manifest.json']) == config['dataset_manifest'], 'Dataset manifest mismatch')
    require(json.loads(files['data/experimental_protocol.json']) == config['experimental_protocol'], 'Experimental protocol mismatch')
    # Verify the author's numerical predictions against the preserved labels and metrics.
    gold = pd.read_json(BytesIO(files['data/prepared/test_gold.jsonl']), lines=True, convert_dates=False)
    reported = pd.read_csv(BytesIO(files['results/author_baseline_metrics.csv'])).set_index('Model')
    for ref in config['experimental_protocol']['author_baselines']:
        name = ref['Model']
        suffix = name.lower().replace('-', '_').replace(' ', '_')
        pred = pd.read_csv(BytesIO(files[f'results/author_baselines/{suffix}.csv']))
        require(pred.task_id.tolist() == gold.task_id.tolist() and np.array_equal(pred.y_true, gold.is_wordplay), 'Author predictions do not align')
        require(pred.y_pred.isin([0, 1]).all(), 'Non-binary author predictions')
        tn, fp, fn, tp = confusion_matrix(pred.y_true, pred.y_pred, labels=[0, 1]).ravel()
        actual = {'N': len(pred), 'Accuracy': accuracy_score(pred.y_true, pred.y_pred), 'Precision': precision_score(pred.y_true, pred.y_pred, zero_division=0), 'Recall': recall_score(pred.y_true, pred.y_pred, zero_division=0), 'F1': f1_score(pred.y_true, pred.y_pred, zero_division=0), 'Macro F1': f1_score(pred.y_true, pred.y_pred, average='macro', zero_division=0), 'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp}
        for key, value in actual.items():
            require(np.isclose(value, ref[key], rtol=0, atol=1e-12) and np.isclose(value, reported.loc[name, key], rtol=0, atol=1e-12), f'Author metric mismatch: {name}, {key}')
        require(reported.loc[name, 'Unknown'] == ref['Unknown'], 'Reported unknown count mismatch')
    write_files(files, output_dir)


def download_and_prepare(output_dir, config):
    """Fetch pinned upstream data, reproduce the four prepared files and author baselines."""
    import requests
    from huggingface_hub import hf_hub_download

    protocol = config['experimental_protocol']
    source = config['dataset_manifest']
    raw_url = f"https://raw.githubusercontent.com/{protocol['dataset']['github_repository']}/{protocol['dataset']['github_revision']}"

    def download(path):
        response = requests.get(f'{raw_url}/{quote(path)}', timeout=120)
        response.raise_for_status()
        return response.content

    def csv(data):
        return pd.read_csv(BytesIO(data), dtype=str, keep_default_na=False)

    def prediction_json(path):
        return pd.read_json(BytesIO(download(path)), orient='index', convert_dates=False)

    raw = {}
    for split, expected in source['files'].items():
        path = hf_hub_download(repo_id=source['dataset_id'], repo_type='dataset', filename=expected['filename'], revision=source['revision'])
        payload = Path(path).read_bytes()
        require(sha256(payload) == expected['sha256'] and len(payload) == expected['size_bytes'], f'Raw file mismatch: {split}')
        raw[split] = csv(payload)
        github = csv(download(f"Data/dataset/{expected['filename']}"))
        require(set(raw[split].columns) == set(github.columns) and raw[split].equals(github[raw[split].columns]), f'Hugging Face/GitHub mismatch: {split}')
    require(raw['dev'].shape == (200, 8) and raw['test'].shape == (2502, 8), 'Unexpected raw dataset shape')
    datasets = prepare_datasets(raw['dev'], raw['test'])
    files = {f'data/prepared/{name}.jsonl': frame.to_json(orient='records', lines=True, force_ascii=False).encode('utf-8') for name, frame in datasets.items()}
    verify_prepared(files, config)
    test, gold = datasets['test_inputs'], datasets['test_gold']
    ref = prediction_json('Data/predictions/wordplay_detection_gigachat_lite_predictions_extended.json')
    ref.index = ref.index.astype(int)
    ref = ref.sort_index()
    require(ref.index.tolist() == list(range(len(test))), 'Reference IDs do not align')
    for row in test.itertuples(index=False):
        prompt = normalize_whitespace(ref.loc[row.task_id, 'user_prompt'])
        prefix = f'Заголовок новости: {normalize_whitespace(row.headline)}'
        require(prompt.startswith(prefix) and normalize_whitespace(row.lead) in prompt[len(prefix):], f'Author prompt mismatch: {row.task_id}')
    rows = []
    for name, filename in AUTHOR_FILES.items():
        metrics, predictions = author_baseline(prediction_json(f'Data/predictions/{filename}'), gold, name)
        expected = next(item for item in protocol['author_baselines'] if item['Model'] == name)
        for key, value in metrics.items():
            if key != 'Model':
                require(np.isclose(value, expected[key], rtol=0, atol=1e-12), f'Author metric mismatch: {name}, {key}')
        rows.append(metrics)
        suffix = name.lower().replace('-', '_').replace(' ', '_')
        files[f'results/author_baselines/{suffix}.csv'] = predictions.to_csv(index=False).encode('utf-8')
    files['results/author_baseline_metrics.csv'] = pd.DataFrame(rows).to_csv(index=False).encode('utf-8')
    for name, obj in [('dataset_manifest', source), ('experimental_protocol', protocol)]:
        files[f'data/{name}.json'] = json.dumps(obj, ensure_ascii=False, indent=4).encode('utf-8')
    write_files(files, output_dir)
