"""Run CLPF from archived responses or explicitly request fresh live predictions."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from kowit_clpf.clpf import predict_clpf
from kowit_clpf.inference import GigaChatBackend, QwenBackend, gigachat_request, require
from kowit_clpf.prompting import load_prompt, object_hash
from run_baselines import load_prepared
from run_inference import verify_archive

ROOT = Path(__file__).resolve().parents[1]
FINAL = 'results/final_evaluation/'


def read_json(archive, path):
    return json.loads(archive.read(FINAL + path))


def read_records(archive, path):
    return [json.loads(line) for line in archive.read(FINAL + path).splitlines()]


class ArchivedBackend:
    """Look up verified cache entries by the regenerated messages, not predicted labels."""
    def __init__(self, archive, config):
        self.archive, self.config = archive, config
        self.verification = verify_archive(archive, config)
        self.protocol = read_json(archive, 'final_protocol.json')
        self.protocol_hash = object_hash(self.protocol)
        self.primary_ids = {r['task_id']: r['request_hash'] for r in read_records(archive, 'test_primary_predictions.jsonl')}
        self.fallback_by_id = {}
        fallback_rows = read_records(archive, 'test_fallback_predictions.jsonl')
        for digest in {r['request_hash'] for r in fallback_rows}:
            cached = read_json(archive, f'cache/qwen_fallback/{digest}.json')
            request = cached['request_config']
            for task_id, messages, generation in zip(request['task_ids'], request['messages'], cached['generations']):
                require(task_id not in self.fallback_by_id, 'Duplicate fallback task')
                self.fallback_by_id[task_id] = (messages, generation)

    def primary(self, task_id, messages):
        request = gigachat_request(self.protocol_hash, 'contrastive_test_v1', task_id, messages,
                                   self.config['primary_model'])
        digest = object_hash(request)
        require(self.primary_ids.get(task_id) == digest, f'Primary request mismatch: {task_id}')
        cached = read_json(self.archive, f'cache/contrastive_test_v1/{digest}.json')
        require(cached['request_config'] == request, f'Primary cache mismatch: {task_id}')
        return cached['generation']

    def fallback(self, task_ids, messages_batch):
        result = []
        for task_id, messages in zip(task_ids, messages_batch):
            expected, generation = self.fallback_by_id[task_id]
            require(expected == messages, f'Fallback prompt mismatch: {task_id}')
            result.append(generation)
        return result

    def verify_predictions(self, results):
        reference = read_records(self.archive, 'test_clpf_predictions.jsonl')
        require([r['task_id'] for r in results] == [r['task_id'] for r in reference], 'Final ID mismatch')
        for row, ref in zip(results, reference):
            for key, value in row.items():
                if key != 'prompt_hash':
                    require(key in ref and value == ref[key], f'Final prediction mismatch: {row["task_id"]}, {key}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['archive', 'live'], default='archive')
    parser.add_argument('--reference-archive', type=Path)
    parser.add_argument('--input-jsonl', type=Path, help='Unlabeled custom inputs for live inference')
    parser.add_argument('--allow-live', action='store_true', help='Explicit opt-in to paid API calls and GPU generation')
    parser.add_argument('--work-dir', type=Path, default=ROOT / 'work')
    args = parser.parse_args()
    config = load_prompt(ROOT / 'configs/inference.json')
    data_config = load_prompt(ROOT / 'configs/data.json')
    contrastive = load_prompt(ROOT / 'prompts/contrastive_linguistic_v1.json')
    binary = load_prompt(ROOT / 'prompts/original_simple.json')
    dev = load_prepared(args.work_dir, 'dev_model', data_config)
    batch_size = config['fallback_model']['batch_size']
    output = args.work_dir / 'results/standalone_clpf' / args.mode
    if args.mode == 'archive':
        if not args.reference_archive or args.input_jsonl or args.allow_live:
            parser.error('Archive mode requires --reference-archive and no live arguments')
        targets = load_prepared(args.work_dir, 'test_inputs', data_config)
        with ZipFile(args.reference_archive) as archive:
            backend = ArchivedBackend(archive, config)
            require(backend.protocol['method']['prompt_config'] == contrastive and
                    backend.protocol['original_simple_prompt'] == binary, 'Prompt configuration mismatch')
            results = predict_clpf(dev, targets, contrastive, binary, backend.primary, backend.fallback, batch_size)
            backend.verify_predictions(results)
            metadata = {'protocol_hash': backend.protocol_hash, 'reference_verified': True,
                        'reference_cache_files_verified': backend.verification['cache_files_verified'],
                        'new_generations': 0}
        print('All reference CLPF prediction checks passed.')
    else:
        if not args.allow_live or not args.input_jsonl or args.reference_archive:
            parser.error('Live mode requires --allow-live and --input-jsonl, without --reference-archive')
        require(not output.exists() or not any(output.iterdir()), 'Live output already exists; preserve it before a new run')
        targets = pd.DataFrame([json.loads(line) for line in args.input_jsonl.read_bytes().splitlines()])
        primary_model, fallback_model = None, None

        def primary(task_id, messages):
            nonlocal primary_model
            if primary_model is None:
                primary_model = GigaChatBackend(config['primary_model'], timeout=config['timeout_seconds'],
                                               attempts=config['max_gigachat_attempts'])
            return primary_model.generate(messages)

        def fallback(task_ids, messages_batch):
            nonlocal fallback_model
            if fallback_model is None:
                fallback_model = QwenBackend(config['fallback_model'])
            return fallback_model.generate_batch(messages_batch)

        results = predict_clpf(dev, targets, contrastive, binary, primary, fallback, batch_size)
        metadata = {'reference_verified': False, 'input_sha256': hashlib.sha256(args.input_jsonl.read_bytes()).hexdigest(),
                    'new_generations': len(results) + sum(r['fallback_required'] for r in results),
                    'fallback_batching': 'CLPF-only; differs from the joint archived CLPF/Extended batches'}
    output.mkdir(parents=True, exist_ok=True)
    predictions = output / 'predictions.jsonl'
    predictions.write_text(''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in results), encoding='utf-8')
    summary = {'mode': args.mode, 'samples': len(results), 'fallback_samples': sum(r['fallback_required'] for r in results),
               'binary_coverage': sum(r['binary_response_available'] for r in results) / len(results),
               'predictions_sha256': hashlib.sha256(predictions.read_bytes()).hexdigest(),
               'inference_config_hash': object_hash(config), 'contrastive_prompt_hash': object_hash(contrastive),
               'binary_prompt_hash': object_hash(binary), **metadata}
    (output / 'manifest.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f'{summary["samples"]} CLPF predictions; {summary["fallback_samples"]} fallback samples.')
    print(f'Binary coverage: {summary["binary_coverage"]:.4f}. Gold labels not loaded.')
    print(f'Results: {output.resolve()}')


if __name__ == '__main__':
    main()
