"""Binary classification metrics and paired statistical comparisons (notebook 09)."""
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from .data import require

COMPARISONS = [
    ('CLPF vs GPT-4o Extended', 'GPT4O_extended', 'CLPF'),
    ('CLPF vs Ultra Extended + Fallback', 'Ultra_extended_fallback', 'CLPF'),
    ('Contrastive vs Ultra Extended', 'Ultra_extended', 'Direct_contrastive'),
    ('Fallback contribution to CLPF', 'Direct_contrastive', 'CLPF'),
    ('Fallback contribution to Ultra Extended', 'Ultra_extended', 'Ultra_extended_fallback')
]


def metrics(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        'N': len(y),
        'Accuracy': accuracy_score(y, pred),
        'Precision': precision_score(y, pred, zero_division=0),
        'Recall': recall_score(y, pred, zero_division=0),
        'F1': f1_score(y, pred, zero_division=0),
        'Macro F1': f1_score(y, pred, average='macro', zero_division=0),
        'TN': int(tn), 'FP': int(fp), 'FN': int(fn), 'TP': int(tp)
    }


def align_predictions(targets, frame, column):
    """Align binary predictions to unique task IDs; validate labels if present."""
    require(targets.task_id.notna().all() and targets.task_id.is_unique, 'Invalid target IDs')
    require(frame.task_id.notna().all() and frame.task_id.is_unique and
            set(frame.task_id) == set(targets.task_id), 'Prediction IDs do not match targets')
    aligned = frame.set_index('task_id').loc[targets.task_id]
    require(aligned[column].isin([0, 1]).all(), 'Non-binary predictions')
    for field in ('headline', 'lead', 'y_true'):
        if field in aligned:
            require(field in targets and np.array_equal(aligned[field].to_numpy(), targets[field].to_numpy()),
                    f'Mismatching {field}')
    return aligned[column].to_numpy(dtype=int)


def summarize(df, methods, coverage):
    """Compute metrics for the full fixed evaluation set, not only valid responses."""
    return pd.DataFrame([
        {'ID': key, 'Method': name, 'Group': group, 'Coverage': coverage[key], **metrics(df.y_true, df[key])}
        for key, (name, group) in methods.items()
    ]).sort_values('F1', ascending=False).reset_index(drop=True)


def compare_methods(df, pairs=COMPARISONS, iterations=10000, seed=42, batch_size=250):
    """Paired stratified percentile bootstrap; McNemar tests paired correctness."""
    require(iterations > 0 and batch_size > 0 and len(pairs) > 0, 'Invalid bootstrap parameters')
    require(df.y_true.isin([0, 1]).all() and set(df.y_true) == {0, 1}, 'Both binary classes required')
    for _, before, after in pairs:
        require(df[before].isin([0, 1]).all() and df[after].isin([0, 1]).all(), 'Non-binary predictions')
    ids = list(dict.fromkeys(key for _, before, after in pairs for key in (before, after)))
    y = df.y_true.to_numpy(dtype=int)
    neg, pos = np.flatnonzero(y == 0), np.flatnonzero(y == 1)

    pred = {key: df[key].to_numpy(dtype=int) for key in ids}
    f1_values = {key: f1_score(y, p) for key, p in pred.items()}
    scores = {key: np.empty(iterations) for key in ids}

    rng = np.random.default_rng(seed)

    for start in range(0, iterations, batch_size):
        n = min(batch_size, iterations - start)
        sn = rng.choice(neg, size=(n, len(neg)), replace=True)
        sp = rng.choice(pos, size=(n, len(pos)), replace=True)

        for key, p in pred.items():
            tp = p[sp].sum(axis=1)
            fp = p[sn].sum(axis=1)
            fn = len(pos) - tp
            scores[key][start:start + n] = 2 * tp / (2 * tp + fp + fn)

    rows = []

    for label, before, after in pairs:
        corrected = int(((pred[before] != y) & (pred[after] == y)).sum())
        introduced = int(((pred[before] == y) & (pred[after] != y)).sum())
        lo, hi = np.quantile(scores[after] - scores[before], [.025, .975])

        rows.append({
            'Comparison': label, 'Before': before, 'After': after,
            'Before F1': f1_values[before], 'After F1': f1_values[after],
            'Delta F1': f1_values[after] - f1_values[before],
            'CI 95% lower': lo, 'CI 95% upper': hi,
            'CI excludes zero': bool(lo > 0 or hi < 0),
            'Corrected errors': corrected, 'Introduced errors': introduced,
            'McNemar p-value': binomtest(corrected, corrected + introduced, p=.5,
                                        alternative='two-sided').pvalue if corrected + introduced else 1.0
        })

    statistical = pd.DataFrame(rows)

    individual = pd.DataFrame([
        {'ID': key, 'F1': f1_values[key],
         'CI 95% lower': np.quantile(scores[key], .025),
         'CI 95% upper': np.quantile(scores[key], .975)}
        for key in ids
    ])

    return statistical, individual
