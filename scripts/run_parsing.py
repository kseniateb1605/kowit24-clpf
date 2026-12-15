"""Reparse archived LLM responses and verify every saved parser field; no inference."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from kowit_clpf.parsing import (parse_binary_answer, parse_extended, parse_primary,
                               parse_verification_answer_normalized)

ROOT = Path(__file__).resolve().parents[1]
PROPOSED = 'results/proposed_method/'
FINAL = 'results/final_evaluation/'


def read_records(archive, path, digest=None):
    data = archive.read(path)
    if digest is not None and hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'Checksum mismatch: {path}')
    records = [json.loads(line) for line in data.splitlines()]
    if len({row['task_id'] for row in records}) != len(records):
        raise ValueError(f'Duplicate task IDs: {path}')
    return records


def verify(records, parser):
    statuses = Counter()
    for row in records:
        parsed = parser(row)
        for key, value in parsed.items():
            if key not in row or row[key] != value:
                raise ValueError(f'Parser mismatch: task_id={row["task_id"]}, field={key}')
        statuses[parsed.get('verification_status', parsed.get('status'))] += 1
    return {'records': len(records), 'statuses': dict(statuses)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--split', choices=['development', 'test'], required=True)
    cli.add_argument('--reference-archive', type=Path, required=True)
    cli.add_argument('--work-dir', type=Path, default=ROOT / 'work')
    args = cli.parse_args()
    with ZipFile(args.reference_archive) as archive:
        if args.split == 'development':
            selected = json.loads(archive.read(PROPOSED + 'selected_method.json'))
            if selected['method_id'] != 'M8_fallback':
                raise ValueError('Unexpected selected method')
            records = read_records(archive, selected['contrastive_predictions'])
            if len(records) != 199:
                raise ValueError('Expected 199 Development records')
            results = {'contrastive': verify(records, lambda r: parse_verification_answer_normalized(
                r['raw_answer'], r['headline'], r['finish_reason']))}
        else:
            frozen = json.loads(archive.read(FINAL + 'final_predictions_manifest.json'))
            if frozen['predictions_frozen'] is not True:
                raise ValueError('Expected frozen predictions')
            hashes = {item['Path']: item['SHA-256'] for item in frozen['files']}
            paths = {'primary': FINAL + 'test_primary_predictions.jsonl',
                     'extended': FINAL + 'ultra_extended_baseline/predictions.jsonl',
                     'fallback': FINAL + 'test_fallback_predictions.jsonl'}
            # The fallback records are covered by the full evaluation manifest, not the
            # five-file frozen prediction manifest.
            evaluation = json.loads(archive.read(FINAL + 'evaluation_manifest.json'))
            full_hashes = evaluation['files']
            results = {}
            primary = read_records(archive, paths['primary'], hashes[paths['primary']])
            extended = read_records(archive, paths['extended'], hashes[paths['extended']])
            fallback = read_records(archive, paths['fallback'], full_hashes[paths['fallback']])
            if len(primary) != 2500 or len(extended) != 2500:
                raise ValueError('Expected 2500 records for each primary model strategy')
            routed = {r['task_id'] for r in primary + extended if r['finish_reason'] == 'blacklist'}
            if {r['task_id'] for r in fallback} != routed:
                raise ValueError('Fallback record IDs do not match blacklist routing')
            results['primary'] = verify(primary, lambda r: parse_primary(r, r))
            results['extended'] = verify(extended, lambda r: parse_extended(r, r))
            results['fallback'] = verify(fallback, lambda r: parse_binary_answer(r['raw_answer']))
    output = args.work_dir / 'results/standalone_parsing' / args.split
    output.mkdir(parents=True, exist_ok=True)
    (output / 'parser_summary.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    for name, result in results.items():
        print(f'{name}: {result["records"]} responses verified; {result["statuses"]}')
    print('All reference parser checks passed.')
    print(f'Results: {output.resolve()}')


if __name__ == '__main__':
    main()
