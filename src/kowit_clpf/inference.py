"""Inference backends for the frozen CLPF experiment; imports are lazy."""
import copy
import json
import os
import time
from importlib.metadata import version
from pathlib import Path

from .prompting import object_hash


def require(condition, message):
    if not condition:
        raise ValueError(message)


def gigachat_request(protocol_hash, strategy, task_id, messages, metadata):
    return {'protocol_hash': protocol_hash, 'strategy': strategy, 'split': 'test',
            'task_id': int(task_id), 'messages': messages, 'model_id': metadata['model_id'],
            'model_version': metadata['expected_model_version'],
            'generation_config': metadata['generation_config']}


def fallback_request(protocol_hash, task_ids, messages, signature, environment):
    return {'protocol_hash': protocol_hash, 'task_ids': [int(i) for i in task_ids],
            'messages': messages, 'inference': signature, 'environment': environment}


def unpack_gigachat(result, metadata, elapsed):
    if not result.get('choices'):
        raise RuntimeError('GigaChat returned no choices.')
    choice = result['choices'][0]
    message, usage = choice['message'], result.get('usage') or {}
    finish_reason = choice.get('finish_reason')
    if finish_reason == 'error':
        raise RuntimeError('GigaChat returned a generation error.')
    require(result.get('model') == metadata['expected_model_version'], 'Unexpected returned model version')
    return {'raw_answer': message.get('content') or '', 'requested_model': metadata['model_id'],
            'returned_model': result.get('model'), 'provider': metadata['provider'],
            'finish_reason': finish_reason, 'created': result.get('created'),
            'input_tokens': usage.get('prompt_tokens'), 'output_tokens': usage.get('completion_tokens'),
            'total_tokens': usage.get('total_tokens'), 'precached_prompt_tokens': usage.get('precached_prompt_tokens'),
            'reasoning_tokens': usage.get('reasoning_tokens'), 'has_reasoning': bool(message.get('reasoning_content')),
            'generation_time_seconds': elapsed, 'raw_response': result}


class GigaChatBackend:
    def __init__(self, metadata, ca_bundle=None, timeout=120, attempts=4):
        from gigachat import GigaChat
        require(version('gigachat') == metadata['sdk_version'], 'Unexpected GigaChat SDK version')
        credentials = os.environ.get('GIGACHAT_AUTH_KEY')
        require(bool(credentials), 'Set GIGACHAT_AUTH_KEY in the environment')
        ca_bundle = ca_bundle or os.environ.get('GIGACHAT_CA_BUNDLE')
        if ca_bundle is not None:
            require(Path(ca_bundle).is_file(), 'CA bundle not found')
        self.metadata, self.attempts = metadata, attempts
        require(attempts > 0, 'Expected positive retry count')
        kwargs = {'ca_bundle_file': str(ca_bundle)} if ca_bundle else {}
        self.client = GigaChat(credentials=credentials, scope=metadata['scope'],
                               base_url=metadata['base_url'], timeout=timeout, **kwargs)
        models = self.client.get_models().model_dump(by_alias=True)['data']
        require(metadata['model_id'] in {model['id'] for model in models}, 'Model unavailable')

    def generate(self, messages):
        import httpx
        from gigachat.models import Chat, Messages
        request = Chat(model=self.metadata['model_id'], messages=[Messages(**m) for m in messages],
                       **self.metadata['generation_config'])
        for attempt in range(self.attempts):
            try:
                start = time.perf_counter()
                response = self.client.chat(request)
                return unpack_gigachat(response.model_dump(mode='json', by_alias=True),
                                       self.metadata, time.perf_counter() - start)
            except Exception as exc:
                code = getattr(exc, 'status_code', None)
                if code is None:
                    code = getattr(getattr(exc, 'response', None), 'status_code', None)
                retryable = isinstance(exc, httpx.TransportError) or code in {408, 429, 500, 502, 503, 504}
                if not retryable or attempt == self.attempts - 1:
                    raise
                time.sleep(2 ** (attempt + 1))


class QwenBackend:
    def __init__(self, signature):
        import sys
        import torch
        import transformers
        import accelerate
        import bitsandbytes as bnb
        from transformers import AutoTokenizer, Qwen3_5ForCausalLM, BitsAndBytesConfig
        expected = signature['environment']
        require(signature['generation_config'] == {'do_sample': False, 'max_new_tokens': 128,
                                                   'enable_thinking': False}, 'Unexpected generation config')
        require(signature['batch_size'] == 4 and signature['random_seed'] == 42, 'Unexpected batch or seed')
        require(signature['quantization'] == '4bit-nf4' and signature['double_quantization']
                and signature['compute_dtype'] == 'torch.float16', 'Unexpected quantization')
        require(torch.cuda.is_available(), 'Frozen Qwen backend requires CUDA, not macOS MPS')
        self.environment = {'python': sys.version.split()[0], 'torch': torch.__version__,
                            'transformers': transformers.__version__, 'accelerate': accelerate.__version__,
                            'bitsandbytes': bnb.__version__, 'cuda': torch.version.cuda,
                            'gpu': torch.cuda.get_device_name(0)}
        for name in ('torch', 'transformers', 'accelerate', 'bitsandbytes', 'cuda'):
            require(self.environment[name] == expected[name], f'Unexpected {name} version')
        require(self.environment['gpu'] == signature['gpu'], 'Unexpected GPU for frozen experiment')
        self.signature, self.torch = signature, torch
        torch.manual_seed(signature['random_seed'])
        torch.cuda.manual_seed_all(signature['random_seed'])
        self.tokenizer = AutoTokenizer.from_pretrained(signature['model_id'], revision=signature['model_revision'],
                                                       trust_remote_code=False)
        self.tokenizer.padding_side = 'left'
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        require(object_hash(self.tokenizer.chat_template) == signature['chat_template_hash'], 'Chat template mismatch')
        require(self.tokenizer.pad_token_id == signature['pad_token_id'] and
                self.tokenizer.padding_side == signature['padding_side'], 'Tokenizer padding mismatch')
        self.model = Qwen3_5ForCausalLM.from_pretrained(
            signature['model_id'], revision=signature['model_revision'],
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16),
            device_map={'': 0}, dtype=torch.float16, trust_remote_code=False)
        self.model.eval()
        require(json.loads(self.model.generation_config.to_json_string()) == signature['base_generation_config'],
                'Base generation config mismatch')

    def generate_batch(self, messages_batch):
        if not messages_batch:
            return []
        require(len(messages_batch) <= self.signature['batch_size'], 'Batch size exceeds frozen protocol')
        torch, tokenizer, model = self.torch, self.tokenizer, self.model
        prompts = [tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                    enable_thinking=False) for messages in messages_batch]
        inputs = tokenizer(prompts, padding=True, truncation=False, add_special_tokens=False, return_tensors='pt')
        lengths = inputs['attention_mask'].sum(dim=1).tolist()
        width = inputs['input_ids'].shape[1]
        inputs = inputs.to(model.get_input_embeddings().weight.device)
        config = copy.deepcopy(model.generation_config)
        config.do_sample = False
        config.max_new_tokens = self.signature['generation_config']['max_new_tokens']
        config.temperature, config.top_p, config.top_k = 1.0, 1.0, 50
        config.repetition_penalty, config.num_beams = 1.0, 1
        config.pad_token_id, config.use_cache = tokenizer.pad_token_id, True
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            outputs = model.generate(**inputs, generation_config=config)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        answers = tokenizer.batch_decode(outputs[:, width:], skip_special_tokens=True)
        require(len(answers) == len(messages_batch), 'Unexpected number of responses')
        return [{'raw_answer': answer, 'input_tokens': int(length), 'batch_size': len(messages_batch),
                 'batch_time_seconds': elapsed, 'amortized_time_seconds': elapsed / len(messages_batch)}
                for answer, length in zip(answers, lengths)]
