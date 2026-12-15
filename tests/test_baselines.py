import numpy as np
import pandas as pd
import pytest
from kowit_clpf.baselines import (extract_text_statistics, prepare_features,
    make_baseline_pipeline, evaluate_predictions, development_predictions,
    test_predictions as predict_test, STAT_FEATURES)


def sample():
    return pd.DataFrame({'task_id': range(10), 'headline': ['слово 2!' if i % 2 else 'другой текст' for i in range(10)],
                         'lead': ['контекст'] * 10, 'is_wordplay': [i % 2 for i in range(10)]})


def test_statistics_and_context():
    assert extract_text_statistics('слово 2!') == {'n_chars': 8, 'n_words': 2, 'mean_word_length': 3,
        'n_punctuation': 1, 'n_digits': 1, 'has_digits': 1}
    frame = sample()
    a, b = prepare_features(frame), prepare_features(frame, True)
    pd.testing.assert_frame_equal(a[STAT_FEATURES], b[STAT_FEATURES])
    assert b.headline.iloc[0] == frame.headline.iloc[0] + '\nконтекст'


def test_pipeline_and_metrics():
    with pytest.raises(ValueError):
        make_baseline_pipeline()
    assert evaluate_predictions([0, 0, 1, 1], [0, 1, 1, 1])['F1'] == pytest.approx(.8)
    with pytest.raises(ValueError):
        evaluate_predictions([0, 1], [0, 2])


def test_development_and_unlabeled_test():
    dev = sample()
    result = development_predictions(dev)
    assert len(result) == 10 and result.fold.value_counts().eq(2).all()
    assert result.filter(regex='^B').shape == (10, 11)
    assert np.isin(result.filter(regex='^B'), [0, 1]).all()
    with pytest.raises(ValueError):
        predict_test(dev, dev)
    pred = predict_test(dev, dev.drop(columns='is_wordplay'))
    assert len(pred) == 110 and pred.method_id.nunique() == 11
