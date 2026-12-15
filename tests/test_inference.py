import pytest

from kowit_clpf.inference import fallback_request, gigachat_request, unpack_gigachat
from kowit_clpf.prompting import object_hash


def metadata():
    return {'model_id': 'GigaChat-3-Ultra', 'expected_model_version': 'GigaChat-3-Ultra:example',
            'provider': 'Sber', 'generation_config': {'temperature': .0001, 'max_tokens': 512, 'stream': False}}


def test_request_identity():
    messages = [{'role': 'user', 'content': 'Example'}]
    a = gigachat_request('protocol', 'contrastive_test_v1', 1, messages, metadata())
    b = gigachat_request('protocol', 'contrastive_test_v1', 2, messages, metadata())
    assert a['split'] == 'test' and a['messages'] == messages
    assert object_hash(a) != object_hash(b)


def test_unpack_gigachat():
    raw = {'model': metadata()['expected_model_version'], 'choices': [
        {'message': {'content': None}, 'finish_reason': 'blacklist'}],
        'usage': {'prompt_tokens': 5, 'completion_tokens': 0, 'total_tokens': 5}}
    result = unpack_gigachat(raw, metadata(), .1)
    assert result['raw_answer'] == '' and result['finish_reason'] == 'blacklist'
    assert result['input_tokens'] == 5 and result['raw_response'] == raw
    with pytest.raises(ValueError, match='model version'):
        unpack_gigachat({**raw, 'model': 'different'}, metadata(), .1)
    with pytest.raises(RuntimeError, match='no choices'):
        unpack_gigachat({'choices': []}, metadata(), .1)


def test_fallback_request_preserves_order():
    messages = [[{'role': 'user', 'content': 'A'}], [{'role': 'user', 'content': 'B'}]]
    a = fallback_request('protocol', [3, 2], messages, {'batch_size': 4}, {'gpu': 'T4'})
    b = fallback_request('protocol', [2, 3], messages[::-1], {'batch_size': 4}, {'gpu': 'T4'})
    assert a['task_ids'] == [3, 2] and a['messages'] == messages
    assert object_hash(a) != object_hash(b)
