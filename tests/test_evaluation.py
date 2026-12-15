import numpy as np
import pandas as pd
import pytest
from kowit_clpf.evaluation import align_predictions, compare_methods, metrics


def test_binary_metrics():
    result = metrics([0, 0, 1, 1], [0, 1, 1, 1])
    assert (result['TN'], result['FP'], result['FN'], result['TP']) == (1, 1, 0, 2)
    assert result['F1'] == pytest.approx(.8)
    assert result['Accuracy'] == .75


def test_alignment_and_rejection():
    targets = pd.DataFrame({'task_id': [1, 2], 'y_true': [0, 1]})
    pred = pd.DataFrame({'task_id': [2, 1], 'y_pred': [1, 0], 'y_true': [1, 0]})
    np.testing.assert_array_equal(align_predictions(targets, pred, 'y_pred'), [0, 1])
    with pytest.raises(ValueError):
        align_predictions(targets, pred.assign(task_id=[1, 1]), 'y_pred')
    with pytest.raises(ValueError):
        align_predictions(targets, pred.assign(y_true=[0, 0]), 'y_pred')


def test_paired_bootstrap_and_mcnemar():
    df = pd.DataFrame({'y_true': [0, 0, 1, 1], 'a': [0, 1, 0, 1], 'b': [0, 0, 1, 1]})
    pairs = [('same', 'a', 'a'), ('improved', 'a', 'b')]
    stats, individual = compare_methods(df, pairs, iterations=200, seed=42, batch_size=25)
    row = stats.iloc[0]
    assert row['Delta F1'] == row['CI 95% lower'] == row['CI 95% upper'] == 0
    assert row['McNemar p-value'] == 1
    row = stats.iloc[1]
    assert row['Corrected errors'] == 2 and row['Introduced errors'] == 0
    assert row['McNemar p-value'] == .5
    stats2, individual2 = compare_methods(df, pairs, iterations=200, seed=42, batch_size=25)
    pd.testing.assert_frame_equal(stats, stats2)
    pd.testing.assert_frame_equal(individual, individual2)
