import pandas as pd
import pytest
from kowit_clpf.retrieval import normalize_anchor_text, retrieve_test, retrieve_development


def pool():
    return pd.DataFrame([{'task_id': i, 'headline': f'пример текста {i}', 'lead': '',
                          'article_url': f'url{i}', 'is_wordplay': i % 2,
                          'annotations_flat': []} for i in range(12)])


def test_normalization():
    assert normalize_anchor_text('«Зона»\u00a0теста') == '"Зона" теста'
    assert normalize_anchor_text('Зона') != normalize_anchor_text('Зима')


def test_contrastive_order_and_exclusions():
    dev = pool()
    test = pd.DataFrame([{'task_id': 0, 'headline': 'ПРИМЕР ТЕКСТА 0', 'lead': '', 'article_url': 'url1'}])
    examples, records = retrieve_test(dev, test)
    assert [item['label'] for item in examples['0']] == [1, 0, 1, 0]
    assert records.example_task_id.is_unique
    assert not records.example_task_id.isin([0, 1]).any()
    assert records.similarity.between(0, 1).all()
    with pytest.raises(ValueError, match='gold labels'):
        retrieve_test(dev, test.assign(is_wordplay=1))


def test_development_folds_are_disjoint():
    examples, records = retrieve_development(pool())
    assert len(examples) == 12 and len(records) == 48
    assert records.target_fold.ne(records.example_fold).all()
    assert records.target_task_id.ne(records.example_task_id).all()
    assert records.groupby('target_task_id').example_label.sum().eq(2).all()
