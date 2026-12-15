"""Build frozen CLPF prompts and verify them against archived requests; no inference."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from kowit_clpf.prompting import build_binary_messages, build_contrastive_messages, load_prompt, object_hash
from kowit_clpf.retrieval import retrieve_development, retrieve_test
from run_baselines import load_prepared

ROOT = Path(__file__).resolve().parents[1]
PROPOSED = 'results/proposed_method/'
FINAL = 'results/final_evaluation/'


def jsonl(archive, name):
    return [json.loads(line) for line in archive.read(name).splitlines()]


def verify_development(archive, messages, prompt):
    selected = json.loads(archive.read(PROPOSED + 'selected_method.json'))
    assert selected['prompt_config'] == prompt
    records = jsonl(archive, selected['contrastive_predictions'])
    assert len(records) == len(messages) and {int(r['task_id']) for r in records} == set(messages)
    for row in records:
        digest = row['request_hash']
        path = PROPOSED + f'cache/gigachat_3_ultra/contrastive_linguistic_v1/{digest}.json'
        request = json.loads(archive.read(path))['request_config']
        assert object_hash(request) == digest
        assert messages[int(row['task_id'])] == request['messages'], row['task_id']


def verify_test(archive, messages, manifest, targets, prompt, simple):
    protocol = json.loads(archive.read(FINAL + 'final_protocol.json'))
    assert protocol['method']['prompt_config'] == prompt
    assert protocol['original_simple_prompt'] == simple
    with archive.open(FINAL + 'test_prompt_manifest.csv') as file:
        reference = pd.read_csv(file)
    pd.testing.assert_frame_equal(manifest, reference, check_dtype=False)
    records = jsonl(archive, FINAL + 'test_primary_predictions.jsonl')
    assert len(records) == len(messages) and {int(r['task_id']) for r in records} == set(messages)
    for row in records:
        digest = row['request_hash']
        path = FINAL + f'cache/contrastive_test_v1/{digest}.json'
        request = json.loads(archive.read(path))['request_config']
        assert object_hash(request) == digest
        assert messages[int(row['task_id'])] == request['messages'], row['task_id']
    target_by_id = targets.set_index('task_id')
    fallback = jsonl(archive, FINAL + 'test_fallback_predictions.jsonl')
    checked = set()
    for digest in sorted({row['request_hash'] for row in fallback}):
        path = FINAL + f'cache/qwen_fallback/{digest}.json'
        request = json.loads(archive.read(path))['request_config']
        assert object_hash(request) == digest
        ids = request['task_ids']
        assert not checked.intersection(ids)
        expected = [build_binary_messages(target_by_id.loc[task_id], simple) for task_id in ids]
        assert expected == request['messages'], digest
        checked.update(ids)
    assert checked == {row['task_id'] for row in fallback} and len(checked) == len(fallback)
    return len(checked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['development', 'test'], default='test')
    parser.add_argument('--work-dir', type=Path, default=ROOT / 'work')
    parser.add_argument('--reference-archive', type=Path)
    args = parser.parse_args()
    config = load_prompt(ROOT / 'configs/data.json')
    prompt = load_prompt(ROOT / 'prompts/contrastive_linguistic_v1.json')
    simple = load_prompt(ROOT / 'prompts/original_simple.json')
    dev = load_prepared(args.work_dir, 'dev_model', config)
    if args.split == 'development':
        targets = dev
        examples, _ = retrieve_development(dev)
    else:
        targets = load_prepared(args.work_dir, 'test_inputs', config)
        examples, _ = retrieve_test(dev, targets)
    targets = targets.sort_values('task_id').reset_index(drop=True)
    messages = {int(row.task_id): build_contrastive_messages(row, examples[str(int(row.task_id))], prompt)
                for _, row in targets.iterrows()}
    manifest = pd.DataFrame([
        {'task_id': key, 'prompt_hash': object_hash(value),
         'system_prompt_chars': len(value[0]['content']), 'user_prompt_chars': len(value[1]['content'])}
        for key, value in messages.items()
    ])
    if args.reference_archive:
        with ZipFile(args.reference_archive) as archive:
            if args.split == 'development':
                verify_development(archive, messages, prompt)
            else:
                count = verify_test(archive, messages, manifest, targets, prompt, simple)
                print(f'{count} fallback prompts verified.')
        print('All reference prompt checks passed.')
    output = args.work_dir / 'results/standalone_prompting' / args.split
    output.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output / 'prompt_manifest.csv', index=False)
    print(f'{len(messages)} contrastive prompts prepared.')
    print(f'Results: {output.resolve()}')


if __name__ == '__main__':
    main()
