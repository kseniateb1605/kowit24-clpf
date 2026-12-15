"""Contrastive demonstration retrieval used in notebooks 05 and 07."""
import re
import unicodedata

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold

RETRIEVAL_CONFIG = dict(analyzer='char_wb', ngram_range=(3, 5), lowercase=True,
                        sublinear_tf=True, norm='l2', min_df=1)
QUOTE_TRANSLATION = str.maketrans({c: '"' for c in '«»“”„‟'})
GOLD_COLUMNS = {'is_wordplay', 'y_true', 'annotations', 'annotations_flat', 'wordplay_types'}


def normalize_anchor_text(text):
    text = unicodedata.normalize('NFC', str(text)).translate(QUOTE_TRANSLATION)
    return re.sub(r'\s+', ' ', text).strip()


def sorted_inputs(frame):
    required = {'task_id', 'headline', 'lead', 'article_url'}
    if not required.issubset(frame.columns) or frame.task_id.isna().any() or not frame.task_id.is_unique:
        raise ValueError('Missing input columns or invalid task IDs')
    if frame[['headline', 'lead']].isna().any().any():
        raise ValueError('Missing headline or lead')
    return frame.sort_values('task_id').reset_index(drop=True).copy()


def development_folds(dev):
    dev = sorted_inputs(dev)
    if not dev.is_wordplay.isin([0, 1]).all():
        raise ValueError('Development labels must be binary')
    dev['fold'] = -1
    for fold, (_, val) in enumerate(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(dev, dev.is_wordplay)):
        dev.loc[val, 'fold'] = fold
    return dev


class ContrastiveRetriever:
    """Fit on the demonstration pool only; return two examples of each class."""
    def __init__(self, pool):
        self.pool = sorted_inputs(pool)
        if not self.pool.is_wordplay.isin([0, 1]).all():
            raise ValueError('Demonstration labels must be binary')
        self.vectorizer = TfidfVectorizer(**RETRIEVAL_CONFIG)
        self.matrix = self.vectorizer.fit_transform(self.pool.headline)
        self.headlines = self.pool.headline.apply(normalize_anchor_text).str.casefold()
        self.urls = self.pool.article_url.astype(str).str.strip()

    def retrieve(self, targets, split='test'):
        if split not in {'test', 'dev'}:
            raise ValueError('Unsupported split')
        targets = sorted_inputs(targets)
        if split == 'test' and GOLD_COLUMNS.intersection(targets.columns):
            raise ValueError('Test inputs must not contain gold labels or annotations')
        if split == 'dev' and ('fold' not in targets or 'fold' not in self.pool):
            raise ValueError('Development retrieval requires fold assignments')
        if split == 'dev' and set(targets.fold).intersection(self.pool.fold):
            raise ValueError('Development targets and pool must belong to disjoint folds')
        similarities = cosine_similarity(self.vectorizer.transform(targets.headline), self.matrix)
        examples_by_id, records = {}, []
        for idx, row in targets.iterrows():
            headline = normalize_anchor_text(row.headline).casefold()
            url = str(row.article_url).strip()
            mask = self.headlines.ne(headline)
            if url not in {'', 'None', 'nan'}:
                mask &= self.urls.ne(url)
            candidates = self.pool.assign(similarity=similarities[idx]).loc[mask]
            candidates = candidates.sort_values(['similarity', 'task_id'], ascending=[False, True])
            positive = candidates.loc[candidates.is_wordplay.eq(1)].head(2)
            negative = candidates.loc[candidates.is_wordplay.eq(0)].head(2)
            if len(positive) != 2 or len(negative) != 2:
                raise ValueError(f'Insufficient contrastive examples for task {row.task_id}')
            task_id = int(row.task_id)
            examples = []
            for (_, pos), (_, neg) in zip(positive.iterrows(), negative.iterrows()):
                for example in (pos, neg):
                    item = {'task_id': int(example.task_id),
                            **({'fold': int(example.fold)} if split == 'dev' else {'source_split': 'dev'}),
                            'headline': example.headline, 'lead': example.lead,
                            'label': int(example.is_wordplay), 'similarity': float(example.similarity),
                            'annotations': [{'anchor': a['headline_substring'], 'mechanism': a['wordplay_type'],
                                             'reference': a.get('reference_string')} for a in example.annotations_flat]}
                    examples.append(item)
                    records.append({'target_task_id': task_id,
                                    **({'target_fold': int(row.fold)} if split == 'dev' else {'target_split': 'test'}),
                                    'target_headline': row.headline, 'position': len(examples),
                                    'example_task_id': item['task_id'],
                                    **({'example_fold': item['fold']} if split == 'dev' else {'example_split': 'dev'}),
                                    'example_headline': item['headline'], 'example_label': item['label'],
                                    'similarity': item['similarity']})
            examples_by_id[str(task_id)] = examples
        return examples_by_id, pd.DataFrame(records)


def retrieve_development(dev):
    """Reproduce notebook 05 using independent fold-specific TF-IDF fits."""
    dev = development_folds(dev)
    examples, frames = {}, []
    for fold in sorted(dev.fold.unique()):
        pool, targets = dev.loc[dev.fold.ne(fold)], dev.loc[dev.fold.eq(fold)]
        selected, records = ContrastiveRetriever(pool).retrieve(targets, split='dev')
        examples.update(selected)
        frames.append(records)
    return dict(sorted(examples.items(), key=lambda x: int(x[0]))), pd.concat(frames, ignore_index=True).sort_values(['target_task_id', 'position']).reset_index(drop=True)


def retrieve_test(dev, test):
    """Reproduce notebook 07, fitting TF-IDF on the entire Development set."""
    return ContrastiveRetriever(dev).retrieve(test, split='test')
