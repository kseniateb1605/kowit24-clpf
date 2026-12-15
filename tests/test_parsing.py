import json

from kowit_clpf.parsing import (parse_binary_answer, parse_extended, parse_primary,
                               parse_verification_answer_normalized)


def answer(**changes):
    return json.dumps({'verdict': 'yes', 'anchor': 'Зона', 'mechanism': 'Polysemy',
                       'explanation': 'Example explanation.', **changes}, ensure_ascii=False)


def test_verification_schema():
    valid = parse_verification_answer_normalized(answer(), 'Зона интересов')
    assert valid['verification_status'] == 'valid' and valid['anchor_match'] == 'exact'
    for raw, reason in [('not JSON', 'invalid_json'), ('[]', 'not_json_object'),
                        ('{}', 'invalid_fields'), (answer(verdict='YES'), 'invalid_verdict'),
                        (answer(anchor=''), 'invalid_anchor'), (answer(anchor='Зима'), 'anchor_not_in_headline'),
                        (answer(mechanism='Other'), 'invalid_mechanism'),
                        (answer(explanation=' '), 'invalid_explanation'),
                        (answer(anchor=None), 'missing_evidence'),
                        (answer(verdict='no'), 'contradictory_mechanism')]:
        assert parse_verification_answer_normalized(raw, 'Зона интересов')['parse_error'] == reason
    assert parse_verification_answer_normalized(answer(verdict='no', mechanism=None, anchor=None), 'Зона')['verification_status'] == 'valid'


def test_anchor_normalization():
    raw = answer(anchor='«Зона»  интересов')
    parsed = parse_verification_answer_normalized(raw, '"Зона"\u00a0интересов')
    assert parsed['verification_status'] == 'valid'
    assert parsed['anchor_match'] == 'normalized'
    assert parsed['anchor'] == '«Зона»  интересов'
    assert parse_verification_answer_normalized(answer(anchor='Зима'), 'Зона')['verification_status'] == 'invalid'


def test_binary_answers():
    for raw, expected, status in [('да', 1, 'valid'), ('ДА.', 1, 'valid'), ('«да»', 1, 'valid'),
                                  ('«НЕТ!»', 0, 'valid'), ('не\u00a0знаю', 0, 'unknown'),
                                  (None, 0, 'invalid'), ('', 0, 'invalid'),
                                  ('Да, присутствует игра слов.', 0, 'invalid'), ('yes', 0, 'invalid')]:
        parsed = parse_binary_answer(raw)
        assert (parsed['y_pred'], parsed['status']) == (expected, status)
        assert parsed['parse_ok'] == (status != 'invalid')
        assert parsed['binary_valid'] == (status == 'valid')


def test_blacklist_only_routing():
    row = {'headline': 'Зона'}
    for finish in ['stop', 'length', 'blacklist']:
        parsed = parse_primary({'raw_answer': answer(), 'finish_reason': finish}, row)
        assert parsed['fallback_required'] == (finish == 'blacklist')
        assert parsed['direct_y_pred'] == int(finish == 'stop')
    invalid = parse_primary({'raw_answer': 'bad json', 'finish_reason': 'stop'}, row)
    assert invalid['direct_y_pred'] == 0 and not invalid['fallback_required']
    extended = parse_extended({'raw_answer': 'да', 'finish_reason': 'blacklist'}, row)
    assert extended['y_pred'] == 0 and extended['status'] == 'invalid' and extended['fallback_required']
