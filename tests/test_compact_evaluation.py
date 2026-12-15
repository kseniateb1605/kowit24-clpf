"""Integrity checks for the curated Test predictions used by the evaluation CLI."""
import hashlib
import importlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / 'results/final_evaluation/own_test_predictions.jsonl'


@pytest.fixture
def evaluator(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
    return importlib.import_module('evaluate')


@pytest.fixture
def records():
    return [
        json.loads(line)
        for line in PREDICTIONS.read_bytes().splitlines()
    ]


def test_original_compact_predictions(evaluator):
    raw = PREDICTIONS.read_bytes()
    frame = evaluator.load_compact_predictions(PREDICTIONS)

    assert len(frame) == 2500
    assert frame.task_id.is_unique
    assert set(frame.columns) == {
        'task_id', *evaluator.COMPACT_METHODS
    }
    assert PREDICTIONS.read_bytes() == raw


def test_compact_hash_mismatch(evaluator, tmp_path):
    path = tmp_path / 'predictions.jsonl'
    path.write_bytes(PREDICTIONS.read_bytes() + b'\n')

    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        evaluator.load_compact_predictions(path)


@pytest.mark.parametrize('case, message', [
    ('count', 'Unexpected compact prediction count'),
    ('missing_field', 'Unexpected compact prediction fields'),
    ('extra_field', 'Unexpected compact prediction fields'),
    ('invalid_id', 'Invalid compact task ID'),
    ('nonbinary', 'Non-binary compact predictions'),
    ('boolean', 'Non-binary compact predictions'),
    ('duplicate_id', 'Duplicate compact task IDs'),
])
def test_compact_structure(
    evaluator, records, tmp_path, monkeypatch, case, message
):
    if case == 'count':
        records.pop()
    elif case == 'missing_field':
        records[0].pop('CLPF')
    elif case == 'extra_field':
        records[0]['y_true'] = 0
    elif case == 'invalid_id':
        records[0]['task_id'] = str(records[0]['task_id'])
    elif case == 'nonbinary':
        records[0]['CLPF'] = 2
    elif case == 'boolean':
        records[0]['CLPF'] = True
    elif case == 'duplicate_id':
        records[0]['task_id'] = records[1]['task_id']

    raw = (
        '\n'.join(json.dumps(row) for row in records) + '\n'
    ).encode()

    path = tmp_path / 'predictions.jsonl'
    path.write_bytes(raw)

    # Isolate structural validation from the independent checksum check.
    monkeypatch.setattr(
        evaluator,
        'COMPACT_SHA256',
        hashlib.sha256(raw).hexdigest(),
    )

    with pytest.raises(ValueError, match=message):
        evaluator.load_compact_predictions(path)


def test_invalid_predictions_rejected_before_prepared_data(
    evaluator, tmp_path, monkeypatch
):
    path = (
        tmp_path / evaluator.FINAL / 'own_test_predictions.jsonl'
    )
    path.parent.mkdir(parents=True)
    path.write_bytes(PREDICTIONS.read_bytes() + b'\n')

    def unexpected_read(*args, **kwargs):
        pytest.fail(
            'Prepared data was read before prediction integrity validation'
        )

    monkeypatch.setattr(
        evaluator, 'load_prepared', unexpected_read
    )

    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        evaluator.evaluate_compact(
            tmp_path / 'work',
            {},
            reference_root=tmp_path,
        )
