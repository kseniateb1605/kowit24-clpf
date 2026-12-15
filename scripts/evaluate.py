"""Recompute frozen Test metrics and statistical comparisons without model generation."""
import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from kowit_clpf.data import require
from kowit_clpf.evaluation import align_predictions, compare_methods, metrics, summarize
from kowit_clpf.prompting import object_hash
from run_baselines import load_prepared

ROOT = Path(__file__).resolve().parents[1]
FINAL = 'results/final_evaluation/'
REPORT = 'results/report/'
COLUMNS = ['Accuracy', 'Precision', 'Recall', 'F1', 'Macro F1', 'TN', 'FP', 'FN', 'TP']


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_records(data):
    return pd.read_json(BytesIO(data), lines=True, convert_dates=False)


def evaluate_archive(work, config, archive_path, check_standalone=False):
    with ZipFile(archive_path) as archive:
        require(len(archive.namelist()) == len(set(archive.namelist())), 'Duplicate ZIP entries')
        protocol = json.loads(archive.read(FINAL + 'final_protocol.json'))
        frozen = json.loads(archive.read(FINAL + 'final_predictions_manifest.json'))
        protocol_hash = object_hash(protocol)
        require(frozen['predictions_frozen'] is True and frozen['protocol_hash'] == protocol_hash,
                'Prediction manifest does not match protocol')
        require(protocol['method']['method_id'] == 'M8_fallback', 'Unexpected selected method')
        paths = {item['Path']: item['SHA-256'] for item in frozen['files']}
        expected = ['classical_baselines/predictions.jsonl', 'test_primary_predictions.jsonl',
                    'test_clpf_predictions.jsonl', 'ultra_extended_baseline/predictions.jsonl',
                    'ultra_extended_baseline/final_predictions.jsonl']
        require(len(frozen['files']) == 5 and set(paths) == {FINAL + p for p in expected}, 'Unexpected frozen files')
        frames = {}
        for path in expected:
            payload = archive.read(FINAL + path)
            require(sha(payload) == paths[FINAL + path], f'Frozen file hash mismatch: {path}')
            frames[path] = read_records(payload)
    prepared = config['experimental_protocol']['prepared_files']
    for name in ('dev_model', 'test_inputs'):
        require(protocol['input_hashes'][name] == prepared[name]['sha256'], f'Protocol input mismatch: {name}')
    load_prepared(work, 'dev_model', config)
    inputs = load_prepared(work, 'test_inputs', config)
    # Gold is read only after all five frozen prediction files have been verified.
    gold = load_prepared(work, 'test_gold', config)
    require(len(inputs) == len(gold) == protocol['test_samples'] == 2500, 'Unexpected Test size')
    require(inputs.task_id.is_unique and gold.task_id.is_unique and set(inputs.task_id) == set(gold.task_id), 'Test IDs mismatch')
    require(gold.is_wordplay.value_counts().to_dict() == {0: 1259, 1: 1241}, 'Unexpected class counts')
    df = inputs[['task_id', 'headline', 'lead']].merge(gold[['task_id', 'is_wordplay']], on='task_id', validate='one_to_one')
    df = df.sort_values('task_id').reset_index(drop=True).rename(columns={'is_wordplay': 'y_true'})
    methods, coverage = {}, {}

    def register(key, frame, column, name, group, cov=None):
        require(key not in methods, f'Duplicate method: {key}')
        df[key] = align_predictions(df, frame, column)
        methods[key], coverage[key] = (name, group), cov

    classical, primary, clpf, ultra, ultra_final = (frames[p] for p in expected)
    require(classical['split'].eq('test').all() and set(classical.method_id) == set(protocol['planned_classical_comparisons']), 'Classical protocol mismatch')
    if check_standalone:
        local = read_records((work / 'results/standalone_baselines/test/predictions.jsonl').read_bytes())
        pd.testing.assert_frame_equal(local.reset_index(drop=True), classical.reset_index(drop=True), check_dtype=False)
        root = work / 'results/standalone_clpf/archive'
        raw = (root / 'predictions.jsonl').read_bytes()
        manifest = json.loads((root / 'manifest.json').read_text())
        require(manifest['predictions_sha256'] == sha(raw) and manifest['protocol_hash'] == protocol_hash and
                manifest['reference_verified'] is True and manifest['new_generations'] == 0, 'Standalone CLPF manifest mismatch')
        local = read_records(raw)
        for column in ('final_y_pred', 'direct_y_pred', 'fallback_required', 'binary_response_available'):
            np.testing.assert_array_equal(align_predictions(df, local, column), align_predictions(df, clpf, column))
        print('Standalone classical and CLPF predictions match frozen Test predictions.')
    for key, frame in classical.groupby('method_id', sort=False):
        require(frame.method.nunique() == 1, f'Inconsistent method name: {key}')
        register(key, frame, 'y_pred', frame.method.iloc[0], 'Classical')
    for suffix in ('simple', 'extended'):
        frame = pd.read_csv(work / 'results/author_baselines' / f'gpt_4o_{suffix}.csv')
        register('GPT4O_' + suffix, frame, 'y_pred', 'GPT-4o ' + suffix.title() + ' (authors)', 'Author LLM')
    for frame in (primary, clpf, ultra, ultra_final):
        require(frame.protocol_hash.eq(protocol_hash).all(), 'Prediction protocol mismatch')
    register('Direct_contrastive', primary, 'direct_y_pred', 'Direct Contrastive', 'Proposed',
             float((primary.verification_status.eq('valid') & primary.verdict.isin(['yes', 'no'])).mean()))
    register('CLPF', clpf, 'final_y_pred', 'CLPF', 'Proposed', float(clpf.binary_response_available.mean()))
    register('Ultra_extended', ultra, 'y_pred', 'Ultra Extended', 'LLM Baseline', float(ultra.binary_valid.mean()))
    register('Ultra_extended_fallback', ultra_final, 'final_y_pred', 'Ultra Extended + Fallback', 'LLM Baseline', float(ultra_final.binary_response_available.mean()))
    for frame, key in ((clpf, 'Direct_contrastive'), (ultra_final, 'Ultra_extended')):
        aligned = frame.set_index('task_id').loc[df.task_id]
        require(aligned.fallback_required.isin([True, False]).all(), 'Invalid routing flag')
        routed = aligned.fallback_required.to_numpy(dtype=bool)
        np.testing.assert_array_equal(routed, aligned.finish_reason.eq('blacklist').to_numpy())
        np.testing.assert_array_equal(aligned.final_y_pred.to_numpy()[~routed], df[key].to_numpy()[~routed])
        np.testing.assert_array_equal(aligned.final_y_pred.to_numpy()[routed], aligned.fallback_y_pred.to_numpy()[routed])
    require(len(methods) == 17, 'Unexpected method count')
    summary = summarize(df, methods, coverage)
    indexed = summary.set_index('ID')
    for suffix in ('simple', 'extended'):
        name = 'GPT-4o ' + suffix.title()
        ref = next(x for x in config['experimental_protocol']['author_baselines'] if x['Model'] == name)
        for key in COLUMNS:
            require(np.isclose(indexed.loc['GPT4O_' + suffix, key], ref[key], rtol=0, atol=1e-12), f'Author metric mismatch: {name}, {key}')
    main = indexed.loc[['GPT4O_extended', 'CLPF'], COLUMNS].T
    main['Difference'] = main.CLPF - main.GPT4O_extended
    main.index.name = 'Metric'
    main.columns.name = None
    statistical, individual = compare_methods(df)
    tables = {'test_metrics.csv': summary, 'main_comparison.csv': main.reset_index(),
              'statistical_comparison.csv': statistical, 'individual_f1_intervals.csv': individual}
    metadata = {'protocol_hash': protocol_hash, 'predictions_hash': object_hash(frozen), 'test_samples': len(df),
                'methods': len(methods), 'development_f1': protocol['method']['development_f1'],
                'test_f1': float(indexed.loc['CLPF', 'F1']), 'bootstrap_iterations': 10000, 'seed': 42,
                'confidence_level': .95, 'paired': True, 'stratified': True, 'interval': 'percentile',
                'mcnemar': 'exact two-sided', 'multiple_comparison_adjustment': False,
                'standalone_predictions_checked': check_standalone, 'new_generations': 0}
    return tables, metadata


COMPACT_SHA256 = '24ef528dee2f47f225ce8e8a47c017397979b7957864ba42c2c2743c2c30b93c'
COMPACT_METHODS = (
    'B0', 'B1', 'B2', 'B3', 'B4', 'B5', 'B6',
    'B3_context', 'B4_context', 'B5_context', 'B6_context',
    'Ultra_extended', 'Ultra_extended_fallback', 'Direct_contrastive', 'CLPF',
)


def load_compact_predictions(path):
    """Validate the curated, frozen binary predictions before reading Test gold."""
    raw = path.read_bytes()
    require(sha(raw) == COMPACT_SHA256, 'Compact prediction SHA-256 mismatch')
    records = [json.loads(line) for line in raw.splitlines()]
    require(len(records) == 2500, 'Unexpected compact prediction count')
    fields = {'task_id', *COMPACT_METHODS}
    for record in records:
        require(isinstance(record, dict) and set(record) == fields, 'Unexpected compact prediction fields')
        require(type(record['task_id']) is int, 'Invalid compact task ID')
        require(all(type(record[key]) is int and record[key] in (0, 1)
                    for key in COMPACT_METHODS), 'Non-binary compact predictions')
    frame = pd.DataFrame(records)
    require(frame.task_id.is_unique, 'Duplicate compact task IDs')
    return frame


def evaluate_compact(work, config, reference_root=ROOT):
    """Recompute classification and paired statistics from curated predictions."""
    predictions = load_compact_predictions(reference_root / FINAL / 'own_test_predictions.jsonl')
    inputs = load_prepared(work, 'test_inputs', config)
    gold = load_prepared(work, 'test_gold', config)
    require(len(inputs) == len(gold) == 2500, 'Unexpected Test size')
    require(inputs.task_id.is_unique and gold.task_id.is_unique and
            set(inputs.task_id) == set(gold.task_id), 'Test IDs mismatch')
    require(gold.is_wordplay.value_counts().to_dict() == {0: 1259, 1: 1241}, 'Unexpected class counts')
    df = (gold[['task_id', 'is_wordplay']].rename(columns={'is_wordplay': 'y_true'})
          .sort_values('task_id').reset_index(drop=True))
    method_ids = list(COMPACT_METHODS)
    for key in method_ids:
        df[key] = align_predictions(df, predictions, key)
    author_hashes = {}
    for suffix in ('simple', 'extended'):
        path = work / 'results/author_baselines' / f'gpt_4o_{suffix}.csv'
        raw = path.read_bytes()
        frame = pd.read_csv(BytesIO(raw))
        require('y_true' in frame, 'Missing author reference labels')
        key = 'GPT4O_' + suffix
        df[key] = align_predictions(df, frame, 'y_pred')
        author_hashes[key] = sha(raw)
        method_ids.append(key)
    require(len(method_ids) == 17, 'Unexpected method count')
    summary = pd.DataFrame([{'ID': key, **metrics(df.y_true, df[key])} for key in method_ids])
    summary = summary.sort_values('F1', ascending=False).reset_index(drop=True)
    indexed = summary.set_index('ID')
    for suffix in ('simple', 'extended'):
        name = 'GPT-4o ' + suffix.title()
        ref = next(x for x in config['experimental_protocol']['author_baselines'] if x['Model'] == name)
        for key in ['N', *COLUMNS]:
            require(np.isclose(indexed.loc['GPT4O_' + suffix, key], ref[key], rtol=0, atol=1e-12),
                    f'Author metric mismatch: {name}, {key}')
    main = indexed.loc[['GPT4O_extended', 'CLPF'], COLUMNS].T
    main['Difference'] = main.CLPF - main.GPT4O_extended
    main.index.name = 'Metric'
    main.columns.name = None
    statistical, individual = compare_methods(df)
    tables = {'test_metrics.csv': summary, 'main_comparison.csv': main.reset_index(),
              'statistical_comparison.csv': statistical, 'individual_f1_intervals.csv': individual}
    references = {'test_metrics.csv': FINAL + 'final_test_metrics.csv',
                  'main_comparison.csv': REPORT + 'main_comparison.csv',
                  'statistical_comparison.csv': FINAL + 'test_paired_comparison.csv',
                  'individual_f1_intervals.csv': FINAL + 'individual_f1_intervals.csv'}
    for name, table in tables.items():
        reference = pd.read_csv(reference_root / references[name])
        pd.testing.assert_frame_equal(table, reference[table.columns], check_dtype=False, rtol=0, atol=1e-12)
    metadata = {'evaluation_mode': 'compact', 'compact_predictions_sha256': COMPACT_SHA256,
                'test_gold_sha256': config['experimental_protocol']['prepared_files']['test_gold']['sha256'],
                'author_predictions_sha256': author_hashes, 'test_samples': len(df), 'methods': len(method_ids),
                'test_f1': float(indexed.loc['CLPF', 'F1']), 'bootstrap_iterations': 10000, 'seed': 42,
                'confidence_level': .95, 'paired': True, 'stratified': True, 'interval': 'percentile',
                'mcnemar': 'exact two-sided', 'multiple_comparison_adjustment': False,
                'coverage_recomputed': False, 'reference_columns_verified': True,
                'verified_columns': {name: table.columns.tolist() for name, table in tables.items()},
                'new_generations': 0}
    return tables, metadata


def verify_report(tables, metadata, archive_path):
    with ZipFile(archive_path) as archive:
        require(len(archive.namelist()) == len(set(archive.namelist())), 'Duplicate ZIP entries')
        manifest = json.loads(archive.read(REPORT + 'manifest.json'))
        for key in ('protocol_hash', 'predictions_hash', 'test_samples'):
            require(manifest[key] == metadata[key], f'Report provenance mismatch: {key}')
        for name, table in tables.items():
            path = REPORT + name
            raw = archive.read(path)
            require(sha(raw) == manifest['files'][path], f'Report checksum mismatch: {name}')
            pd.testing.assert_frame_equal(table, pd.read_csv(BytesIO(raw)), check_dtype=False, rtol=0, atol=1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--reference-archive', type=Path, help='Original notebook 07 archive')
    mode.add_argument('--compact', action='store_true', help='Use curated Test predictions and prepared upstream data')
    parser.add_argument('--report-archive', type=Path, help='Optional notebook 09 archive for numerical verification')
    parser.add_argument('--check-standalone', action='store_true', help='Also check outputs of run_baselines.py and run_clpf.py')
    parser.add_argument('--work-dir', type=Path, default=ROOT / 'work')
    args = parser.parse_args()
    config = json.loads((ROOT / 'configs/data.json').read_text())
    if args.compact:
        if args.report_archive or args.check_standalone:
            parser.error('--report-archive and --check-standalone require --reference-archive')
        tables, metadata = evaluate_compact(args.work_dir, config)
        print('Classification metrics and statistical columns match the curated reference tables (atol=1e-12).')
        print('Coverage and response-status metrics are not recomputed in compact mode.')
        output = args.work_dir / 'results/standalone_evaluation_compact'
    else:
        tables, metadata = evaluate_archive(args.work_dir, config, args.reference_archive, args.check_standalone)
        if args.report_archive:
            verify_report(tables, metadata, args.report_archive)
            print('All four reference report tables match (atol=1e-12).')
        output = args.work_dir / 'results/standalone_evaluation'
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / name, index=False)
    if not args.compact:
        metadata['report_verified'] = args.report_archive is not None
    metadata['files'] = {name: sha((output / name).read_bytes()) for name in tables}
    (output / 'manifest.json').write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n')
    print(f'{metadata["methods"]} methods; {metadata["test_samples"]} Test samples. No new generations.')
    print(tables['main_comparison.csv'].to_string(index=False))
    print(tables['statistical_comparison.csv'][['Comparison', 'Delta F1', 'CI 95% lower', 'CI 95% upper', 'McNemar p-value']].to_string(index=False))
    print(f'Results: {output.resolve()}')


if __name__ == '__main__':
    main()
