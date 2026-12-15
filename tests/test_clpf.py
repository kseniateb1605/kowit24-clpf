import json

import pandas as pd
import pytest
from kowit_clpf.clpf import predict_clpf


def fixtures():
    dev = pd.DataFrame([{'task_id': i, 'headline': f'пример {i}', 'lead': '', 'article_url': f'url{i}',
                         'is_wordplay': i % 2, 'annotations_flat': []} for i in range(8)])
    targets = pd.DataFrame([{'task_id': 100 + i, 'headline': 'Зона', 'lead': '', 'article_url': f'test{i}'}
                            for i in range(4)])
    prompt = {'base_system_prompt': 'system', 'additional_instruction': 'instruction',
              'user_template': '{headline}\n{lead}'}
    binary = {'system_prompt': 'binary', 'user_template': '{headline}\n{lead}'}
    return dev, targets, prompt, binary


def test_end_to_end_routing():
    answer = json.dumps({'verdict': 'yes', 'anchor': 'Зона', 'mechanism': 'Polysemy', 'explanation': 'example'})
    seen = []
    def primary(task_id, messages):
        assert 'Пример 4' in messages[0]['content']
        return {'raw_answer': answer if task_id == 100 else 'bad json',
                'finish_reason': 'blacklist' if task_id in (102, 103) else 'stop'}
    def fallback(ids, messages):
        seen.extend(ids)
        assert len(ids) == len(messages) == 1
        return [{'raw_answer': 'да' if ids[0] == 102 else 'не знаю'}]
    results = predict_clpf(*fixtures(), primary, fallback, batch_size=1)
    assert seen == [102, 103]
    assert [r['final_y_pred'] for r in results] == [1, 0, 1, 0]
    assert [r['binary_response_available'] for r in results] == [True, False, True, False]
    assert [r['prediction_source'] for r in results] == ['gigachat_3_ultra'] * 2 + ['qwen35_9b'] * 2


def test_gold_rejected_before_generation():
    dev, targets, prompt, binary = fixtures()
    def forbidden(*args):
        pytest.fail('Generation must not be called')
    with pytest.raises(ValueError, match='gold labels'):
        predict_clpf(dev, targets.assign(y_true=0), prompt, binary, forbidden, forbidden)


def test_missing_fallback_response():
    with pytest.raises(ValueError, match='number of fallback responses'):
        predict_clpf(*fixtures(), lambda *_: {'raw_answer': '', 'finish_reason': 'blacklist'}, lambda *_: [])
