"""End-to-end CLPF classification with interchangeable generation backends."""
from .inference import require
from .parsing import parse_binary_answer, parse_primary
from .prompting import build_binary_messages, build_contrastive_messages, object_hash
from .retrieval import retrieve_test, sorted_inputs


def predict_clpf(dev, targets, contrastive_prompt, binary_prompt, primary, fallback, batch_size=4):
    """Classify unlabeled targets; backends receive task IDs and exact messages.

    primary(task_id, messages) returns a generation dictionary.
    fallback(task_ids, messages_batch) returns one generation per task in order.
    Only blacklist responses are routed to the fallback model.
    """
    require(isinstance(batch_size, int) and batch_size > 0, 'Invalid batch size')
    targets = sorted_inputs(targets)
    require(len(targets) > 0, 'No targets')
    examples, _ = retrieve_test(dev, targets)
    results, pending = [], []
    for _, row in targets.iterrows():
        task_id = int(row.task_id)
        require(task_id == row.task_id, 'Task IDs must be integers')
        messages = build_contrastive_messages(row, examples[str(task_id)], contrastive_prompt)
        generation = primary(task_id, messages)
        parsed = parse_primary(generation, row)
        result = {'task_id': task_id, 'prompt_hash': object_hash(messages),
                  'raw_answer': generation['raw_answer'], 'finish_reason': generation['finish_reason'],
                  **parsed, 'fallback_y_pred': None, 'fallback_status': None, 'fallback_raw_answer': None,
                  'final_y_pred': parsed['direct_y_pred'], 'prediction_source': 'gigachat_3_ultra',
                  'binary_response_available': parsed['verification_status'] == 'valid'
                  and parsed['verdict'] in {'yes', 'no'}}
        results.append(result)
        if parsed['fallback_required']:
            pending.append((result, build_binary_messages(row, binary_prompt)))
    for start in range(0, len(pending), batch_size):
        batch = pending[start:start + batch_size]
        generations = fallback([r['task_id'] for r, _ in batch], [m for _, m in batch])
        require(len(generations) == len(batch), 'Unexpected number of fallback responses')
        for (result, _), generation in zip(batch, generations):
            parsed = parse_binary_answer(generation['raw_answer'])
            result.update(fallback_y_pred=parsed['y_pred'], fallback_status=parsed['status'],
                          fallback_raw_answer=generation['raw_answer'], final_y_pred=parsed['y_pred'],
                          prediction_source='qwen35_9b', binary_response_available=parsed['binary_valid'])
    return results
