"""Shared block sampling for Transformers and vLLM."""
from collections import defaultdict

import torch
from transformers import GenerationConfig

if __package__:
    from .utils.reward import compute_srt_reward, compute_sequence_log_probability
else:
    from utils.reward import compute_srt_reward, compute_sequence_log_probability


def _sample(model, backend, prefixes, length, tokenizer, temperature):
    if backend is not None:
        from vllm import SamplingParams
        params = SamplingParams(max_tokens=length, temperature=temperature,
                                top_p=1.0, top_k=-1, skip_special_tokens=False,
                                spaces_between_special_tokens=False)
        outputs = backend.generate(prompt_token_ids=prefixes.tolist(),
                                   sampling_params=params, use_tqdm=False)
        return [prefixes.new_tensor(o.outputs[0].token_ids) for o in outputs]
    # Isolate the sampling law from model-specific truncation and penalties.
    config = GenerationConfig(do_sample=True, temperature=temperature, top_k=0,
                              top_p=1.0, eos_token_id=tokenizer.eos_token_id,
                              pad_token_id=tokenizer.pad_token_id)
    rows = model.generate(prefixes, generation_config=config, max_new_tokens=length,
                          use_model_defaults=False, attention_mask=torch.ones_like(prefixes))
    return rows[:, prefixes.size(1):]


def _visible(ids, tokenizer, stops):
    """Return visible text, consumed tokens (including terminal event), and reason."""
    values = ids.tolist()
    end, reason = len(values), None
    for i, token in enumerate(values):
        if token == tokenizer.eos_token_id:
            end, reason = i + 1, 'eos'
            break
        if token == tokenizer.pad_token_id:
            # With EOS already handled, the first PAD here was sampled.
            # Score the event once and hide it from the decoded answer.
            end, reason = i + 1, 'pad'
            break
    # Explicit stop tokens may be invisible in decoded output.
    special = set(getattr(tokenizer, "all_special_tokens", ()))
    stop_ids = {tokenizer.convert_tokens_to_ids(s) for s in stops if s in special}
    for i, token in enumerate(values[:end]):
        if token in stop_ids:
            end, reason = i + 1, 'eos'
            break
    visible_end = end - 1 if reason == "pad" else end
    text = tokenizer.decode(values[:visible_end], skip_special_tokens=True)
    hits = [(text.index(s), s) for s in stops if s and s in text]
    if hits:
        pos, stop = min(hits)
        lo, hi = 0, end
        while lo < hi:
            mid = (lo + hi) // 2
            if stop in tokenizer.decode(values[:mid], skip_special_tokens=True):
                hi = mid
            else:
                lo = mid + 1
        return text[:pos], lo, 'stop'
    return text, end, reason


def _ratio(model, proposal, rows, prefix, lengths, temperature):
    # Chunk the forward passes so a full M*K batch of vocabulary logits
    # never has to be resident on the accelerator.
    result = []
    chunk_size = max(1, min(4, 4096 // (rows.size(1) - prefix)))
    for batch, sizes in zip(rows.split(chunk_size), lengths.split(chunk_size)):
        def score(net):
            return compute_sequence_log_probability(
                net, batch, prefix, temperature=temperature, lengths=sizes)[0]
        result.append(score(model) - score(proposal))
    return torch.cat(result)


@torch.no_grad()
def generate(model, extract_fn, input_ids, tokenizer, max_length, block_size,
             m_candidates, k_monte_carlo, until, temperature, lambda_param,
             use_importance_sampling=False, small_model=None, vllm_model=None):
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or not input_ids.shape[1]:
        raise ValueError("Expected one nonempty prompt")
    if max_length < 0:
        raise ValueError("max_length must be nonnegative")
    if min(block_size, m_candidates, k_monte_carlo, temperature, lambda_param) <= 0:
        raise ValueError("Block size, sample counts, temperature and lambda must be positive")
    if use_importance_sampling and (small_model is None or model is None):
        raise ValueError("Importance sampling requires two Transformers models")
    stops = [until] if isinstance(until, str) else (until or [])
    history = []
    prompt_len = input_ids.size(1)
    current = input_ids
    m, k = m_candidates, k_monte_carlo
    while current.size(1) - prompt_len < max_length:
        offset = current.size(1) - prompt_len
        width = min(block_size, max_length - offset)
        blocks = _sample(model, vllm_model, current.repeat(m, 1), width, tokenizer, temperature)
        groups = defaultdict(list)
        texts = [[] for _ in range(m)]
        endings = []
        ratios = torch.zeros((m, k), device=current.device, dtype=torch.float32)
        for i, block in enumerate(blocks):
            ids = torch.cat((current[0], block))
            text, end, reason = _visible(ids[prompt_len:], tokenizer, stops)
            endings.append((text, end, reason))
            remaining = max_length - (len(ids) - prompt_len)
            if reason or not remaining or len(block) < width:
                texts[i] = [text] * k
            else:
                groups[remaining].append((i, ids))

        for remaining, group in groups.items():
            prefixes = torch.stack([ids for _, ids in group]).repeat_interleave(k, 0)
            suffixes = _sample(small_model if use_importance_sampling else model,
                               None if use_importance_sampling else vllm_model,
                               prefixes, remaining, tokenizer, temperature)
            lengths = []
            for j, suffix in enumerate(suffixes):
                i = group[j // k][0]
                ids = torch.cat((prefixes[j, prompt_len:], suffix))
                text, end, _ = _visible(ids, tokenizer, stops)
                texts[i].append(text)
                lengths.append(end - (prefixes.size(1) - prompt_len))
            if use_importance_sampling:
                rows = torch.cat((prefixes, suffixes), dim=1)
                delta = _ratio(model, small_model, rows, prefixes.size(1),
                               rows.new_tensor(lengths), temperature)
                ratios[[i for i, _ in group]] = delta.reshape(-1, k)

        flat = [t for group in texts for t in group]
        rewards, history = compute_srt_reward(extract_fn, flat, texts, history)
        log_energy = ratios + ratios.new_tensor(rewards) / lambda_param
        weights = torch.logsumexp(log_energy, dim=1).softmax(0)
        choice = torch.multinomial(weights, 1).item()
        text, end, reason = endings[choice]
        if reason == 'stop':
            current = torch.cat((input_ids, input_ids.new_tensor(
                [tokenizer.encode(text, add_special_tokens=False)[:max_length]])), 1)
        else:
            keep = end - offset - int(reason == "pad")
            current = torch.cat((current, blocks[choice][:keep].unsqueeze(0)), 1)
        if reason or len(blocks[choice]) < width:
            break
    return current
