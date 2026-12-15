"""Exact message construction for the selected CLPF and binary prompts."""
import hashlib
import json
from pathlib import Path


def load_prompt(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def object_hash(value):
    serialized = json.dumps(value, ensure_ascii=False, sort_keys=True,
                            separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(serialized.encode('utf-8')).hexdigest()


def build_binary_messages(row, prompt):
    return [
        {'role': 'system', 'content': prompt['system_prompt']},
        {'role': 'user', 'content': prompt['user_template'].format(
            headline=row['headline'], lead=row['lead'])}
    ]


def build_contrastive_messages(row, examples, prompt):
    if [example['label'] for example in examples] != [1, 0, 1, 0]:
        raise ValueError('Expected two alternating positive and negative demonstrations')
    blocks = []
    for number, example in enumerate(examples, start=1):
        label = 'yes' if example['label'] == 1 else 'no'
        annotations = json.dumps(example['annotations'], ensure_ascii=False, indent=2)
        blocks.append(
            f"Пример {number}\n"
            f"Заголовок: {example['headline']}\n"
            f"Содержание: {example['lead']}\n"
            f"Наличие игры слов: {label}\n"
            f"Аннотации: {annotations}"
        )
    system = '\n\n'.join([prompt['base_system_prompt'], prompt['additional_instruction'], *blocks])
    return build_binary_messages(row, {'system_prompt': system, 'user_template': prompt['user_template']})
