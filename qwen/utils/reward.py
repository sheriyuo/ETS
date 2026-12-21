import torch
import torch.nn.functional as F
from collections import Counter

def compute_entropy(logits):
    probs = F.softmax(logits, dim=-1)
    log_probs = F.log_softmax(logits, dim=-1)
    entropy = -(probs * log_probs).sum(dim=-1)
    return entropy.mean().item()

def compute_self_certainty_reward(logits):
    V = logits.shape[-1]
    lsm = F.log_softmax(logits, dim=-1)
    logV = torch.log(torch.tensor(V, device=logits.device))

    n_positions = logits.shape[0]
    if n_positions == 0:
        return 0.0
    
    token_term = (logV + lsm).sum(dim=-1)
    sc_tokens = -token_term / V
    reward = sc_tokens.mean()
    return reward.item()

def compute_entropy_reward(logits, original_length):
    generated_logits = logits[:, original_length-1:, :]  # [1, T, vocab_size]
    if generated_logits.shape[1] == 0:
        return 0.0
    
    probs = F.softmax(generated_logits, dim=-1)
    log_probs = F.log_softmax(generated_logits, dim=-1)
    # H(p_t) = -sum_{v in V} p_t(v) log p_t(v)
    entropy_per_token = -(probs * log_probs).sum(dim=-1)  # [1, T]
    total_entropy = entropy_per_token.mean()
    reward = -total_entropy
    return reward.item()

def compute_sequence_log_probability(model, full_sequence, original_length, logits=None,
                                     temperature=1.0, lengths=None):
    """Predict each suffix token from its preceding position."""
    labels = full_sequence[:, original_length:]
    n = labels.size(1)
    if not n:
        zero = full_sequence.new_zeros(len(full_sequence), dtype=torch.float32)
        return zero, zero
    if logits is None:
        logits = model(full_sequence[:, :-1], return_dict=True,
                       use_cache=False, logits_to_keep=n).logits
    if logits.size(1) != n:
        logits = logits[:, original_length-1:full_sequence.size(1)-1]
    # Bound temporary float32 memory for long AIME completions.
    parts = []
    for chunk, ids in zip(logits.split(128, 1), labels.split(128, 1)):
        logp = F.log_softmax(chunk.float() / temperature, dim=-1)
        parts.append(logp.gather(-1, ids.unsqueeze(-1)).squeeze(-1))
    values = torch.cat(parts, dim=1)
    if lengths is None:
        return values.sum(1), values.mean(1)
    valid = torch.arange(n, device=labels.device)[None, :] < lengths[:, None]
    total = values.masked_fill(~valid, 0).sum(1)
    return total, total / lengths.clamp_min(1)


def is_valid(ans):
    # For HumanEval
    if ans is None or 'pass' in ans or ans.count('#') >= 10 or ans == ' ':
        return False
    # For MATH500
    if not ans.strip() or ans.lower() in ('[invalidanswer]', '[invalid]'):
        return False
    
    return True

def compute_srt_reward(extract_fn, all_candidate_texts, candidate_block_texts_list, all_candidate_answers=None):
    """
    r(y) = 1[answer(y) = y_pseudo]
    """
    if all_candidate_answers is None:
        all_candidate_answers = []

    for candidate_text in all_candidate_texts:
        candidate_answer = extract_fn(candidate_text)
        if is_valid(candidate_answer):
            all_candidate_answers.append(candidate_answer)

    if not all_candidate_answers:
        return [[0.0] * len(texts) for texts in candidate_block_texts_list], all_candidate_answers
    
    answer_counter = Counter(all_candidate_answers)
    majority_answer = answer_counter.most_common(1)[0][0]
    print(f"SRT: Total {len(all_candidate_answers)} valid answers from {len(all_candidate_texts)} sequences, majority: {majority_answer} with {answer_counter[majority_answer]}")

    block_rewards_list = []
    for block_idx, candidate_block_texts in enumerate(candidate_block_texts_list):
        block_rewards = []
        for candidate_text in candidate_block_texts:
            candidate_answer = extract_fn(candidate_text)
            if candidate_answer is not None and candidate_answer == majority_answer:
                reward = 1.0
            else:
                reward = 0.0
            block_rewards.append(reward)
        block_rewards_list.append(block_rewards)
    
    return block_rewards_list, all_candidate_answers
