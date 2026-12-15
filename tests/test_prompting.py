import hashlib
import json
from pathlib import Path

import pytest
from kowit_clpf.prompting import build_binary_messages, build_contrastive_messages, load_prompt, object_hash

ROOT = Path(__file__).resolve().parents[1]


def test_binary_prompt_preserves_text():
    prompt = load_prompt(ROOT / 'prompts/original_simple.json')
    row = {'headline': 'Тест {слово}', 'lead': 'Описание'}
    assert build_binary_messages(row, prompt) == [
        {'role': 'system', 'content': prompt['system_prompt']},
        {'role': 'user', 'content': 'Заголовок новости: Тест {слово}. Cодержание новости: Описание'}
    ]


def test_contrastive_message_format():
    prompt = {'base_system_prompt': 'Base', 'additional_instruction': 'Contrast', 'user_template': '{headline}\n{lead}'}
    row = {'headline': 'Заголовок', 'lead': 'Текст'}
    examples = [{'headline': f'H{i}', 'lead': 'L', 'label': i % 2, 'annotations': []} for i in range(1, 5)]
    expected = 'Base\n\nContrast\n\n' + '\n\n'.join(
        f'Пример {i}\nЗаголовок: H{i}\nСодержание: L\nНаличие игры слов: {label}\nАннотации: []'
        for i, label in enumerate(['yes', 'no', 'yes', 'no'], 1))
    assert build_contrastive_messages(row, examples, prompt) == [
        {'role': 'system', 'content': expected}, {'role': 'user', 'content': 'Заголовок\nТекст'}]
    with pytest.raises(ValueError):
        build_contrastive_messages(row, examples[::-1], prompt)


def test_object_hash():
    expected = hashlib.sha256('{"a":"слово","b":1}'.encode()).hexdigest()
    assert object_hash({'b': 1, 'a': 'слово'}) == expected
    with pytest.raises(ValueError):
        object_hash({'invalid': float('nan')})
