"""Classical baselines from notebooks 03 (Development) and 07 (Test)."""
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
N_SPLITS = 5
WORD_PATTERN = re.compile(r'[^\W_]+(?:[-‐‑][^\W_]+)*', flags=re.UNICODE)
STAT_FEATURES = ['headline_' + name for name in (
    'n_chars', 'n_words', 'mean_word_length', 'n_punctuation', 'n_digits', 'has_digits')]
BASELINE_CONFIGS = {
    'B2': {'use_stats': True},
    'B3': {'use_word': True},
    'B4': {'use_char': True},
    'B5': {'use_word': True, 'use_char': True},
    'B6': {'use_word': True, 'use_char': True, 'use_stats': True},
}
BASELINE_NAMES = dict(zip(
    ('B0', 'B1', 'B2', 'B3', 'B4', 'B5', 'B6'),
    ('Always Negative', 'Always Positive', 'LR + Stats', 'LR + Word TF-IDF',
     'LR + Char TF-IDF', 'LR + Word + Char', 'LR + Word + Char + Stats')))
CONTEXT_IDS = ('B3', 'B4', 'B5', 'B6')


def extract_text_statistics(text):
    words = WORD_PATTERN.findall(text)
    n_digits = sum(char.isdigit() for char in text)
    return {'n_chars': len(text), 'n_words': len(words),
            'mean_word_length': np.mean([len(word) for word in words]) if words else 0.0,
            'n_punctuation': sum(unicodedata.category(char).startswith('P') for char in text),
            'n_digits': n_digits, 'has_digits': int(n_digits > 0)}


def prepare_features(frame, use_context=False):
    statistics = pd.DataFrame(frame['headline'].apply(extract_text_statistics).tolist(),
                              index=frame.index).add_prefix('headline_')
    features = pd.concat([frame[['headline']].copy(), statistics], axis=1)
    if use_context:
        features['headline'] = frame['headline'] + '\n' + frame['lead']
    if features.isna().any().any():
        raise ValueError('Missing input features')
    return features


def make_baseline_pipeline(use_word=False, use_char=False, use_stats=False):
    transformers = []
    if use_word:
        transformers.append(('word_tfidf', TfidfVectorizer(
            analyzer='word', tokenizer=WORD_PATTERN.findall, token_pattern=None,
            ngram_range=(1, 2), lowercase=True, min_df=1, sublinear_tf=True, norm='l2'), 'headline'))
    if use_char:
        transformers.append(('char_tfidf', TfidfVectorizer(
            analyzer='char_wb', ngram_range=(3, 5), lowercase=True, min_df=1,
            sublinear_tf=True, norm='l2'), 'headline'))
    if use_stats:
        transformers.append(('statistics', StandardScaler(), STAT_FEATURES))
    if not transformers:
        raise ValueError('At least one feature group is required')
    return Pipeline([
        ('features', ColumnTransformer(transformers=transformers, remainder='drop')),
        ('classifier', LogisticRegression(C=1.0, penalty='l2', solver='liblinear',
                                         class_weight=None, max_iter=2000, random_state=SEED))])


def evaluate_predictions(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    if y.ndim != 1 or y.shape != pred.shape or not len(y) or not np.isin(y, [0, 1]).all() or not np.isin(pred, [0, 1]).all():
        raise ValueError('Expected aligned nonempty binary labels and predictions')
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {'N': len(y), 'Accuracy': accuracy_score(y, pred),
            'Precision': precision_score(y, pred, zero_division=0),
            'Recall': recall_score(y, pred, zero_division=0),
            'F1': f1_score(y, pred, zero_division=0),
            'Macro F1': f1_score(y, pred, average='macro', labels=[0, 1], zero_division=0),
            'TN': int(tn), 'FP': int(fp), 'FN': int(fn), 'TP': int(tp)}


def sorted_inputs(frame):
    if frame.empty or frame.task_id.isna().any() or not frame.task_id.is_unique:
        raise ValueError('Expected unique non-null task IDs')
    return frame.sort_values('task_id').reset_index(drop=True)


def development_predictions(dev):
    """Fit preprocessing within each fold; return out-of-fold predictions and fold IDs."""
    dev = sorted_inputs(dev)
    y = dev.is_wordplay.to_numpy(dtype=int)
    splits = list(StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED).split(dev, y))
    folds = np.full(len(dev), -1, dtype=int)
    for fold, (_, val) in enumerate(splits):
        folds[val] = fold
    X, X_context = prepare_features(dev), prepare_features(dev, True)
    result = pd.DataFrame({'task_id': dev.task_id, 'fold': folds, 'y_true': y,
                           'B0': np.zeros_like(y), 'B1': np.ones_like(y)})
    for method, config in BASELINE_CONFIGS.items():
        result[method] = cross_val_predict(make_baseline_pipeline(**config), X, y,
                                           cv=splits, method='predict', n_jobs=1)
    for method in CONTEXT_IDS:
        result[method + '_context'] = cross_val_predict(make_baseline_pipeline(**BASELINE_CONFIGS[method]),
            X_context, y, cv=splits, method='predict', n_jobs=1)
    return result


def test_predictions(dev, test):
    """Fit on Development and predict unlabeled Test; never read Test gold here."""
    dev, test = sorted_inputs(dev), sorted_inputs(test)
    if {'is_wordplay', 'y_true', 'annotations', 'annotations_flat', 'wordplay_types'}.intersection(test.columns):
        raise ValueError('Test inputs must not contain gold labels or annotations')
    y = dev.is_wordplay.to_numpy(dtype=int)
    X, Xt = prepare_features(dev), prepare_features(test)
    Xc, Xtc = prepare_features(dev, True), prepare_features(test, True)
    result = {'B0': np.zeros(len(test), dtype=int), 'B1': np.ones(len(test), dtype=int)}
    for method, config in BASELINE_CONFIGS.items():
        result[method] = make_baseline_pipeline(**config).fit(X, y).predict(Xt)
    for method in CONTEXT_IDS:
        result[method + '_context'] = make_baseline_pipeline(**BASELINE_CONFIGS[method]).fit(Xc, y).predict(Xtc)
    frames = []
    for method, pred in result.items():
        base = method.split('_')[0]
        frames.append(pd.DataFrame({'task_id': test.task_id, 'method_id': method,
            'method': BASELINE_NAMES[base], 'input_type': 'constant' if base in ('B0', 'B1') else
            ('headline + lead' if method.endswith('_context') else 'headline'), 'split': 'test', 'y_pred': pred}))
    return pd.concat(frames, ignore_index=True)
