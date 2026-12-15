"""Verify archived Test inference records without API calls or a GPU."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

from kowit_clpf.inference import fallback_request, gigachat_request, require, unpack_gigachat
from kowit_clpf.prompting import load_prompt, object_hash

ROOT = Path(__file__).resolve().parents[1]
FINAL = 'results/final_evaluation/'


def same(left, right):
    if isinstance(left, float) and isinstance(right, (int, float)):
        return math.isclose(left, right, rel_tol=0, abs_tol=1e-9)
    return left == right


def verify_fields(generation, row):
    for key, value in generation.items():
        require(key in row and same(value, row[key]), f'Generation mismatch: {row.get("task_id", "cache")}, {key}')


def verify_archive(archive, config):
    require(len(archive.namelist()) == len(set(archive.namelist())), 'Duplicate archive paths')
    evaluation = json.loads(archive.read(FINAL + 'evaluation_manifest.json'))
    hashes = evaluation['files']

    def checked(path):
        data = archive.read(path)
        require(hashlib.sha256(data).hexdigest() == hashes[path], f'Checksum mismatch: {path}')
        return data

    def read_json(path):
        return json.loads(checked(path))

    def records(path):
        rows = [json.loads(line) for line in checked(path).splitlines()]
        require(len({r['task_id'] for r in rows}) == len(rows), f'Duplicate IDs: {path}')
        return rows

    protocol = read_json(FINAL + 'final_protocol.json')
    frozen = read_json(FINAL + 'final_predictions_manifest.json')
    protocol_hash = object_hash(protocol)
    require(frozen['predictions_frozen'] is True and evaluation['test_evaluation_completed'] is True,
            'Incomplete final evaluation')
    require(frozen['protocol_hash'] == evaluation['protocol_hash'] == protocol_hash and
            evaluation['predictions_hash'] == object_hash(frozen), 'Protocol mismatch')
    require(protocol['method']['method_id'] == 'M8_fallback', 'Unexpected method')
    for entry in frozen['files']:
        require(hashes[entry['Path']] == entry['SHA-256'], 'Frozen checksum mismatch')
        checked(entry['Path'])
    signature = config['fallback_model']
    require(signature == protocol['fallback_model_config']['inference'], 'Fallback configuration mismatch')
    environment = read_json(FINAL + 'fallback_environment.json')
    for key in ('torch', 'transformers', 'accelerate', 'bitsandbytes', 'cuda'):
        require(environment[key] == signature['environment'][key], f'Archived environment mismatch: {key}')
    require(environment['gpu'] == signature['gpu'], 'Archived GPU mismatch')
    counts, blocked, ids, cache_paths = {}, set(), None, set()
    for label, strategy, metadata_key, path in (
        ('primary', 'contrastive_test_v1', 'primary_model', 'test_primary_predictions.jsonl'),
        ('extended', 'ultra_extended_test_v1', 'ultra_baseline', 'ultra_extended_baseline/predictions.jsonl')
    ):
        metadata = config[metadata_key]
        require(all(protocol[metadata_key][k] == v for k, v in metadata.items()), 'Model configuration mismatch')
        rows = records(FINAL + path)
        current_ids = {r['task_id'] for r in rows}
        require(len(rows) == protocol['test_samples'] == 2500, 'Unexpected Test size')
        require(ids is None or ids == current_ids, 'Test ID mismatch')
        ids = current_ids
        for row in rows:
            digest = row['request_hash']
            cache_path = FINAL + f'cache/{strategy}/{digest}.json'
            cached = read_json(cache_path)
            request, generation = cached['request_config'], cached['generation']
            expected = gigachat_request(protocol_hash, strategy, row['task_id'], request['messages'], metadata)
            require(request == expected and object_hash(request) == digest and
                    row['protocol_hash'] == protocol_hash, f'Request mismatch: {row.get("task_id", "cache")}')
            rebuilt = unpack_gigachat(generation['raw_response'], metadata, generation['generation_time_seconds'])
            verify_fields(rebuilt, generation)
            verify_fields(generation, row)
            if generation['finish_reason'] == 'blacklist':
                blocked.add(row['task_id'])
            cache_paths.add(cache_path)
        counts[label] = len(rows)
    fallback = records(FINAL + 'test_fallback_predictions.jsonl')
    by_id = {row['task_id']: row for row in fallback}
    require(set(by_id) == blocked, 'Fallback IDs do not match blacklist routing')
    seen = set()
    for digest in {r['request_hash'] for r in fallback}:
        path = FINAL + f'cache/qwen_fallback/{digest}.json'
        cached = read_json(path)
        request, generations = cached['request_config'], cached['generations']
        task_ids = request['task_ids']
        expected = fallback_request(protocol_hash, task_ids, request['messages'], signature, environment)
        require(request == expected and object_hash(request) == digest, 'Fallback request mismatch')
        require(0 < len(task_ids) == len(generations) == len(request['messages']) <= signature['batch_size'],
                'Fallback batch mismatch')
        for task_id, generation in zip(task_ids, generations):
            require(task_id not in seen and by_id[task_id]['request_hash'] == digest, 'Fallback ID mismatch')
            verify_fields(generation, by_id[task_id])
            seen.add(task_id)
        cache_paths.add(path)
    require(seen == blocked, 'Incomplete fallback cache')
    require(cache_paths == {p for p in hashes if p.startswith(FINAL + 'cache/')}, 'Unexpected cache files')
    counts['fallback'] = len(seen)
    return {'mode': 'archive_verification', 'protocol_hash': protocol_hash, 'counts': counts,
            'cache_files_verified': len(cache_paths), 'new_generations': 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-archive', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path, default=ROOT / 'work')
    args = parser.parse_args()
    config = load_prompt(ROOT / 'configs/inference.json')
    with ZipFile(args.reference_archive) as archive:
        result = verify_archive(archive, config)
    output = args.work_dir / 'results/standalone_inference'
    output.mkdir(parents=True, exist_ok=True)
    (output / 'inference_summary.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    for label, count in result['counts'].items():
        print(f'{label}: {count} archived generations verified.')
    print(f'{result["cache_files_verified"]} cache files verified. No new generations.')
    print(f'Results: {output.resolve()}')


if __name__ == '__main__':
    main()
