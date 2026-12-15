"""Reproduce contrastive retrieval without invoking a language model."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from kowit_clpf.retrieval import retrieve_development, retrieve_test
from run_baselines import load_prepared

ROOT = Path(__file__).resolve().parents[1]


def verify(examples, records, archive, split):
    prefix = 'results/proposed_method/contrastive' if split == 'development' else 'results/final_evaluation/test_contrastive'
    with ZipFile(archive) as z:
        ref_examples = json.loads(z.read(prefix + '_examples.json'))
        with z.open(prefix + '_retrieval.csv') as f:
            ref_records = pd.read_csv(f, keep_default_na=False)
    pd.testing.assert_frame_equal(records, ref_records, check_dtype=False, rtol=0, atol=1e-12)
    assert examples.keys() == ref_examples.keys()
    for key, group in examples.items():
        expected = ref_examples[key]
        assert len(group) == len(expected)
        for actual, ref in zip(group, expected):
            assert {k: v for k, v in actual.items() if k != 'similarity'} == {k: v for k, v in ref.items() if k != 'similarity'}, key
            np.testing.assert_allclose(actual['similarity'], ref['similarity'], rtol=0, atol=1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['development', 'test'], default='test')
    parser.add_argument('--work-dir', type=Path, default=ROOT / 'work')
    parser.add_argument('--reference-archive', type=Path)
    args = parser.parse_args()
    config = json.loads((ROOT / 'configs/data.json').read_text(encoding='utf-8'))
    dev = load_prepared(args.work_dir, 'dev_model', config)
    if args.split == 'development':
        examples, records = retrieve_development(dev)
    else:
        test = load_prepared(args.work_dir, 'test_inputs', config)
        examples, records = retrieve_test(dev, test)
    if args.reference_archive:
        verify(examples, records, args.reference_archive, args.split)
        print('All reference retrieval checks passed.')
    output = args.work_dir / 'results/standalone_retrieval' / args.split
    output.mkdir(parents=True, exist_ok=True)
    (output / 'contrastive_examples.json').write_text(json.dumps(examples, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    records.to_csv(output / 'contrastive_retrieval.csv', index=False)
    print(f'{len(examples)} targets; {len(records)} retrieved examples.')
    print(f'Results: {output.resolve()}')


if __name__ == '__main__':
    main()
