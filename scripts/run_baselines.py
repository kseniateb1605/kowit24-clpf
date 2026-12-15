"""Run classical Development or Test experiments on the frozen prepared data."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from kowit_clpf.baselines import BASELINE_NAMES, CONTEXT_IDS, development_predictions, evaluate_predictions, test_predictions

ROOT = Path(__file__).resolve().parents[1]


def load_prepared(work, name, config):
    path = work / 'data/prepared' / f'{name}.jsonl'
    raw = path.read_bytes()
    expected = config['experimental_protocol']['prepared_files'][name]
    if hashlib.sha256(raw).hexdigest() != expected['sha256']:
        raise ValueError(f'Input SHA-256 mismatch: {path}')
    return pd.DataFrame([json.loads(line) for line in raw.splitlines()])


def verify_development(result, archive):
    with ZipFile(archive) as z:
        with z.open('results/classical_baselines/oof_predictions.csv') as f:
            ref = pd.read_csv(f).set_index('task_id').loc[result.task_id]
        with z.open('results/classical_baselines/context_oof_predictions.csv') as f:
            context = pd.read_csv(f).set_index('task_id').loc[result.task_id]
    for col in ('fold', 'y_true'):
        np.testing.assert_array_equal(result[col], ref[col])
    for key, name in BASELINE_NAMES.items():
        np.testing.assert_array_equal(result[key], ref[f'{key}: {name}'], err_msg=key)
    for key in CONTEXT_IDS:
        np.testing.assert_array_equal(result[key + '_context'], context[f'{key}: {BASELINE_NAMES[key]} | Headline + Lead'], err_msg=key)


def verify_test(result, archive):
    with ZipFile(archive) as z, z.open('results/final_evaluation/classical_baselines/predictions.jsonl') as f:
        ref = pd.read_json(f, lines=True, convert_dates=False)
    pd.testing.assert_frame_equal(result.reset_index(drop=True), ref.reset_index(drop=True), check_dtype=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['development', 'test'], default='development')
    parser.add_argument('--work-dir', type=Path, default=ROOT / 'work')
    parser.add_argument('--reference-archive', type=Path, help='Optional original 03 or 07 archive for exact prediction checks')
    args = parser.parse_args()
    config = json.loads((ROOT / 'configs/data.json').read_text(encoding='utf-8'))
    dev = load_prepared(args.work_dir, 'dev_model', config)
    output = args.work_dir / 'results' / 'standalone_baselines' / args.split
    if args.split == 'development':
        result = development_predictions(dev)
        if args.reference_archive:
            verify_development(result, args.reference_archive)
        metrics = pd.DataFrame([{'ID': key, **evaluate_predictions(result.y_true, result[key])}
                                for key in result.columns if key.startswith('B')])
        output.mkdir(parents=True, exist_ok=True)
        result.to_csv(output / 'oof_predictions.csv', index=False)
        result[['task_id', 'fold']].to_csv(output / 'development_folds.csv', index=False)
        metrics.to_csv(output / 'metrics.csv', index=False)
        print(metrics.to_string(index=False))
    else:
        test = load_prepared(args.work_dir, 'test_inputs', config)
        result = test_predictions(dev, test)
        if args.reference_archive:
            verify_test(result, args.reference_archive)
        output.mkdir(parents=True, exist_ok=True)
        result.to_json(output / 'predictions.jsonl', orient='records', lines=True, force_ascii=False)
        print(f'{len(result)} Test predictions; gold labels not loaded.')
    if args.reference_archive:
        print('All reference prediction checks passed.')
    print(f'Results: {output.resolve()}')


if __name__ == '__main__':
    main()
