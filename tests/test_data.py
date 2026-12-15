import pandas as pd
import pytest

from kowit_clpf.data import COLUMNS, prepare_datasets, parse_annotations, flatten_annotations, normalize_headline, validate_labels, author_baseline


def sample(headline, label='False'):
    return dict(zip(COLUMNS, ['', '', label, '', '', headline, '', '']))


def test_prepare_preserves_ids_and_separates_gold():
    dev = pd.DataFrame([sample('  SAME '), sample('Unique')])
    test = pd.DataFrame([sample('same'), sample('same'), sample('Other')])
    data = prepare_datasets(dev, test)
    assert data['dev_full'].task_id.tolist() == [0, 1]
    assert data['dev_model'].task_id.tolist() == [1]
    assert data['test_inputs'].task_id.tolist() == [0, 1]
    assert data['test_inputs'].headline.tolist() == ['same', 'Other']
    assert 'is_wordplay' not in data['test_inputs'] and 'annotations' not in data['test_inputs']
    assert data['test_gold'].is_wordplay.tolist() == [0, 0]


def test_annotations_and_normalization():
    assert normalize_headline(' А\u00a0 Б  ') == 'а б'
    assert flatten_annotations(parse_annotations("[[{'wordplay_type': 'Idiom'}]]")) == [{'wordplay_type': 'Idiom'}]
    assert parse_annotations(' ') == []
    with pytest.raises(ValueError):
        validate_labels(pd.DataFrame({'is_wordplay': ['unknown']}))


def test_author_baseline_rule():
    gold = pd.DataFrame({'task_id': [0, 1, 2], 'is_wordplay': [1, 0, 0]})
    responses = pd.DataFrame({'task_id': [2, 0, 1], 'gpt4o_yes_no': ['не знаю', 'Да.', 'нет']})
    metrics, pred = author_baseline(responses, gold, 'GPT-4o Simple')
    assert pred.y_pred.tolist() == [1, 0, 0]
    assert metrics['F1'] == 1 and metrics['Unknown'] == 1
