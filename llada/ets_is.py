import time

import torch
from transformers import AutoTokenizer

if __package__:
    from .guidance import Guidance
    from .extract_fn import gsm8k_extract, humaneval_extract, math_extract, parse_answer_gpqa
else:
    from guidance import Guidance
    from extract_fn import gsm8k_extract, humaneval_extract, math_extract, parse_answer_gpqa


def _draw_log_ratio(reference, proposal, draws, active, temperature):
    """Log p/q for all draws that compete for a position in this step."""
    def score(logits, rows, cols, labels):
        scaled = logits[rows, cols].double() / temperature
        return scaled.gather(-1, labels).squeeze(-1) - scaled.logsumexp(-1)

    delta = torch.zeros_like(draws, dtype=torch.float64)
    # Bound temporary vocabulary tensors independently of the rollout batch.
    for positions in active.nonzero().split(64):
        rows, cols = positions.unbind(1)
        labels = draws[rows, cols, None]
        delta[rows, cols] = (score(reference, rows, cols, labels)
                             - score(proposal, rows, cols, labels))
    return delta.sum(1)


@torch.no_grad()
def gumbel_max_sample(logits, temperature, chunk_size):
    if temperature == 0:
        return torch.argmax(logits, dim=-1)
    B = logits.size(0)
    out = torch.empty((B, logits.size(1)), device=logits.device, dtype=torch.long)
    for i in range(0, B, chunk_size):
        end_pos = min(i + chunk_size, B)
        logits_chunk = logits[i:end_pos]
        logits_chunk = logits_chunk.to(torch.float64) / temperature
        noise = torch.rand_like(logits_chunk, dtype=torch.float64)
        # logits_chunk = logits_chunk.to(torch.float32) / temperature
        # noise = torch.rand_like(logits_chunk, dtype=torch.float32)
        gumbel_noise = -torch.log(-torch.log(noise))
        gumbel_max = logits_chunk + gumbel_noise
        out[i:end_pos] = torch.argmax(gumbel_max, dim=-1)
        del logits_chunk, noise, gumbel_noise, gumbel_max
    return out

def get_num_transfer_tokens(mask_index, steps):
    '''
    In the reverse process, the interval [0, 1] is uniformly discretized into steps intervals.
    Furthermore, because LLaDA employs a linear noise schedule (as defined in Eq. (8)),
    the expected number of tokens transitioned at each step should be consistent.

    This function is designed to precompute the number of tokens that need to be transitioned at each step.
    '''
    mask_num = mask_index.sum(dim=1, keepdim=True)

    base = mask_num // steps
    remainder = mask_num % steps

    num_transfer_tokens = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base

    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, :remainder[i]] += 1

    return num_transfer_tokens

@torch.no_grad()
def substep_generate(
    model, prompt, x, steps, start_step, end_step, remain_steps,
    block_length, current_block, end_block, prompt_index,
    temperature=0., cfg_scale=0., remasking="low_confidence", mask_id=126336,
    use_proposal=False,
):
    """Run reference transitions or sample the same path with cached proposals."""
    if temperature < 0:
        raise ValueError("temperature must be nonnegative")
    log_ratio = torch.zeros(len(x), device=x.device, dtype=torch.float64)
    # Deterministic decoding and classifier-free guidance use the reference
    # directly. There is no proposal correction in those cases.
    cached = use_proposal and temperature > 0 and cfg_scale == 0
    for block in range(current_block, end_block):
        start = prompt.shape[1] + block * block_length
        span = slice(start, start + block_length)
        first = start_step if block == current_block else 0
        last = end_step if block == current_block else steps
        quotas = get_num_transfer_tokens(x[:, span] == mask_id, steps - first)
        past = None
        replace = torch.zeros_like(x, dtype=torch.bool)
        replace[:, span] = True
        for step in range(first, last):
            active = x[:, span] == mask_id
            quota = quotas[:, step - first]
            if not quota.any() or not active.any():
                break
            if cfg_scale > 0:
                unconditional = x.masked_fill(prompt_index, mask_id)
                pair = model(torch.cat((x, unconditional))).logits[:, span]
                cond, uncond = pair.chunk(2)
                reference = uncond + (cfg_scale + 1) * (cond - uncond)
            elif cached and past is None:
                output = model(x, use_cache=True)
                past = output.past_key_values
                reference = output.logits[:, span].clone()
                del output
            else:
                reference = model(x).logits[:, span].clone()

            if cached and step > first and past is not None:
                proposal = model(x[:, span], past_key_values=past, use_cache=True,
                                 replace_position=replace).logits
            else:
                proposal = reference
            draws = gumbel_max_sample(proposal, temperature, chunk_size=1)
            # Use the same transfer rule under both laws. Even discarded
            # proposals affect which positions win confidence-based top-k.
            if proposal is not reference:
                log_ratio += _draw_log_ratio(reference, proposal, draws, active, temperature)
            if remasking == "low_confidence":
                confidence = reference.softmax(-1).gather(-1, draws.unsqueeze(-1)).squeeze(-1)
            elif remasking == "random":
                confidence = torch.rand(draws.shape, device=x.device)
            else:
                raise NotImplementedError(remasking)
            confidence.masked_fill_(~active, -torch.inf)
            order = confidence.argsort(dim=1, descending=True)
            by_rank = torch.arange(block_length, device=x.device) < quota[:, None]
            transfer = torch.zeros_like(active).scatter_(1, order, by_rank) & active
            x[:, span] = torch.where(transfer, draws, x[:, span])
    return x, log_ratio.tolist()


@torch.no_grad()
def guide_generate_is_in_block(
    model, 
    prompt, 
    steps=128, 
    gen_length=128, 
    block_length=128, 
    temperature=0.,
    cfg_scale=0., 
    remasking='low_confidence', 
    mask_id=126336,
    guide_steps=8,
    num_candidates=3,
    monte_carlo_num=3,
    energy_weight=0.1,
    ground_truth=None,
    decode_fn=None,
    task="gsm8k",
    accumulate_x0=False,
    global_vote=False,
    entry_point=None,
    accelerate=False,
):
    x = torch.full((1, prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()

    prompt_index = (x != mask_id)

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    in_block_guide_steps = block_length // (gen_length // guide_steps)
    guidance = Guidance(accumulate_x0, global_vote)

    for num_block in range(num_blocks):
        for guide_step in range(in_block_guide_steps):
            x_batch = x.repeat(num_candidates, 1)
            # generate to x_{t-iB}
            x_batch, _ = substep_generate(
                model,
                prompt,
                x_batch,
                steps,
                start_step=guide_step * (steps // in_block_guide_steps),
                end_step=(guide_step + 1) * (steps // in_block_guide_steps),
                remain_steps=steps * num_blocks - steps * num_block - (guide_step * (steps // in_block_guide_steps)),
                block_length=block_length,
                current_block=num_block,
                end_block=num_block + 1,
                prompt_index=prompt_index.repeat(num_candidates, 1),
                temperature=temperature,
                cfg_scale=cfg_scale,
                remasking=remasking,
                mask_id=mask_id,
            )
            x_batch_mc = x_batch.repeat_interleave(monte_carlo_num, dim=0)
            # generate to x0 for mc estimation
            mc_start_step = (guide_step + 1) * (steps // in_block_guide_steps) if (guide_step + 1) * (steps // in_block_guide_steps) < steps else 0
            mc_current_block = num_block if mc_start_step != 0 else num_block + 1
            x0_batch_mc, log_p_sub = substep_generate(
                model,
                prompt,
                x_batch_mc,
                steps,
                start_step=mc_start_step,
                end_step=steps,
                remain_steps=steps * num_blocks - steps * num_block - ((guide_step + 1) * (steps // in_block_guide_steps)),
                block_length=block_length,
                current_block=mc_current_block,
                end_block=num_blocks,
                prompt_index=prompt_index.repeat(num_candidates * monte_carlo_num, 1),
                temperature=temperature,
                cfg_scale=cfg_scale,
                remasking=remasking,
                mask_id=mask_id,
                use_proposal=accelerate,
            )
            seqs = []
            answers = []
            for i in range(num_candidates * monte_carlo_num):
                tokens = x0_batch_mc[i][prompt.shape[1]:].tolist()
                seqs.append(tokens)
                if decode_fn is not None:
                    generate_text = decode_fn(tokens, skip_special_tokens=False)
                    generate_text = generate_text.split('<|endoftext|>')[0].strip()
                    if task == "gsm8k":
                        extract_answer = gsm8k_extract(generate_text, method="flexible")
                    elif task == "humaneval":
                        extract_answer = humaneval_extract(generate_text, entry_point)
                    elif task in ("math500", "math"):
                        extract_answer = math_extract(generate_text)
                        if extract_answer == "[invalidanswer]":
                            extract_answer = None
                    elif task == "gpqa":
                        extract_answer = parse_answer_gpqa(generate_text)
                    else:
                        raise NotImplementedError(task)
                    answers.append(extract_answer)
            x = guidance.select(x_batch, seqs, answers, log_p_sub, energy_weight)
    return guidance.finish(x, prompt.shape[1])

@torch.no_grad()
def guide_generate_is_cross_block(
    model, 
    prompt, 
    steps=128, 
    gen_length=128, 
    block_length=128, 
    temperature=0.,
    cfg_scale=0., 
    remasking='low_confidence', 
    mask_id=126336,
    guide_steps=8,
    num_candidates=3,
    monte_carlo_num=3,
    energy_weight=0.1,
    ground_truth=None,
    decode_fn=None,
    task="gsm8k",
    accumulate_x0=False,
    global_vote=False,
    entry_point=None,
    accelerate=False,
):
    x = torch.full((1, prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()

    prompt_index = (x != mask_id)

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    guide_step_cross_blocks = (gen_length // guide_steps) // block_length
    guidance = Guidance(accumulate_x0, global_vote)

    for guide_step in range(guide_steps):
        x_batch = x.repeat(num_candidates, 1)
        x_batch, _ = substep_generate(
            model,
            prompt,
            x_batch,
            steps,
            start_step=0,
            end_step=steps,
            remain_steps=steps * num_blocks - (guide_step * (gen_length // guide_steps)),
            block_length=block_length,
            current_block=guide_step * guide_step_cross_blocks,
            end_block=(guide_step + 1) * guide_step_cross_blocks,
            prompt_index=prompt_index.repeat(num_candidates, 1),
            temperature=temperature,
            cfg_scale=cfg_scale,
            remasking=remasking,
            mask_id=mask_id,
        )
        x_batch_mc = x_batch.repeat_interleave(monte_carlo_num, dim=0)
        x0_batch_mc, log_p_sub = substep_generate(
            model,
            prompt,
            x_batch_mc,
            steps,
            start_step=0,
            end_step=steps,
            remain_steps=steps * num_blocks - (guide_step * (gen_length // guide_steps)),
            block_length=block_length,
            current_block=(guide_step + 1) * guide_step_cross_blocks,
            end_block=num_blocks,
            prompt_index=prompt_index.repeat(num_candidates * monte_carlo_num, 1),
            temperature=temperature,
            cfg_scale=cfg_scale,
            remasking=remasking,
            mask_id=mask_id,
            use_proposal=accelerate,
        )
        seqs = []
        answers = []
        for i in range(num_candidates * monte_carlo_num):
            tokens = x0_batch_mc[i][prompt.shape[1]:].tolist()
            seqs.append(tokens)
            if decode_fn is not None:
                generate_text = decode_fn(tokens, skip_special_tokens=False)
                generate_text = generate_text.split('<|endoftext|>')[0].strip()
                if task == "gsm8k":
                    extract_answer = gsm8k_extract(generate_text, method="flexible")
                elif task == "humaneval":
                    extract_answer = humaneval_extract(generate_text, entry_point)
                elif task in ("math500", "math"):
                    extract_answer = math_extract(generate_text)
                    if extract_answer == "[invalidanswer]":
                        extract_answer = None
                elif task == "gpqa":
                    extract_answer = parse_answer_gpqa(generate_text)
                else:
                    raise NotImplementedError(task)
                answers.append(extract_answer)
        x = guidance.select(x_batch, seqs, answers, log_p_sub, energy_weight)
    return guidance.finish(x, prompt.shape[1])

@torch.no_grad()
def generate_vanilla_mc_is(
    model, 
    prompt, 
    steps=128, 
    gen_length=128, 
    block_length=128, 
    temperature=0.,
    cfg_scale=0., 
    remasking='low_confidence', 
    mask_id=126336,
    guide_steps=8,
    num_candidates=3,
    monte_carlo_num=3,
    energy_weight=0.1,
    ground_truth=None,
    decode_fn=None,
    task="gsm8k",
    accumulate_x0=False,
    global_vote=False,
    entry_point=None,
    accelerate=False,
):
    if gen_length // guide_steps <= block_length:
        return guide_generate_is_in_block(
            model,
            prompt,
            steps=steps,
            gen_length=gen_length,
            block_length=block_length,
            temperature=temperature,
            cfg_scale=cfg_scale,
            remasking=remasking,
            mask_id=mask_id,
            guide_steps=guide_steps,
            num_candidates=num_candidates,
            monte_carlo_num=monte_carlo_num,
            energy_weight=energy_weight,
            ground_truth=ground_truth,
            decode_fn=decode_fn,
            task=task,
            accumulate_x0=accumulate_x0,
            global_vote=global_vote,
            entry_point=entry_point,
            accelerate=accelerate
        )
    else:
        return guide_generate_is_cross_block(
            model,
            prompt,
            steps=steps,
            gen_length=gen_length,
            block_length=block_length,
            temperature=temperature,
            cfg_scale=cfg_scale,
            remasking=remasking,
            mask_id=mask_id,
            guide_steps=guide_steps,
            num_candidates=num_candidates,
            monte_carlo_num=monte_carlo_num,
            energy_weight=energy_weight,
            ground_truth=ground_truth,
            decode_fn=decode_fn,
            task=task,
            accumulate_x0=accumulate_x0,
            global_vote=global_vote,
            entry_point=entry_point,
            accelerate=accelerate
        )

def main():
    from model.modeling_llada import LLaDAModelLM
    device = 'cuda'

    model = LLaDAModelLM.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', trust_remote_code=True, dtype=torch.bfloat16).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', trust_remote_code=True)
    # question_raw = "A deep-sea monster rises from the waters once every hundred years to feast on a ship and sate its hunger. Over three hundred years, it has consumed 847 people. Ships have been built larger over time, so each new ship has twice as many people as the last ship. How many people were on the ship the monster ate in the first hundred years?"
    question_raw = '''Question: Kimberly went hiking and took a 4-liter bottle full of water with her. The first time she drank from it, she consumed a quarter of the water in the bottle. Later on, she drank 2/3rd of the remaining water. How much water is left in the bottle (in liters)?
Answer: Her first drink consumed 1/4 * 4 = <<1/4*4=1>>1 liter of water.
Thus there were 4 - 1 = <<4-1=3>>3 liters of water left in the bottle.
Next, she drank 2/3 * 3 = <<2/3*3=2>>2 liters.
Thus, there were 3 - 2 = <<3-2=1>>1 liters remaining.
#### 1
Question: Rachel earned $200 babysitting. She spent 1/4 of the money on lunch. She spent 1/2 of the money on a DVD. How much did Rachel have left?
Answer: Rachel spent 1/4*200 = $<<200*1/4=50>>50 on lunch.
Rachel spent 1/2*200 = $<<200*1/2=100>>100 on a DVD.
Rachel has 200-50-100 = $<<200-50-100=50>>50 left.
#### 50
Question: Jan enters a double dutch competition.  After training she doubles her speed which used to be 70 skips per minute.  How many skips does she do in 5 minutes?
Answer: She does 70*2=<<70*2=140>>140 skips a minute
So he does 140*5=<<140*5=700>>700 skips in the 5 minutes
#### 700
Question: Lauren's social media channel makes $0.50 for every commercial that's viewed and $1.00 for every person who subscribes.  On Tuesday, 100 people watched commercials before viewing her content and 27 people subscribed.  How much money did she make?
Answer: She makes $0.50 for viewed commercials and 100 people watched them on Tuesday for a total of .50*100 = $<<0.50*100=50.00>>50.00
She makes $1.00 for every person who subscribes and she had 27 people sign up so that's 1*27 = $<<1*27=27.00>>27.00
Between the viewed commercials that made $50.00 and the $27.00 she made from new subscribers, she made 50+27 = $<<50+27=77.00>>77.00
#### 77
Question: Jack bought an ice cream cone before jogging to the beach. If the ice cream cone will melt in 10 minutes, the beach is 16 blocks away, and each block is 1/8th of a mile, how fast does Jack need to jog (in miles per hour) to get to the beach before the ice cream melts?
Answer: First find the total distance to the beach: 16 blocks * 1/8 mile/block = <<16*1/8=2>>2 miles
Then find how long in hours Jack has to get to the beach: 10 minutes / 60 minutes/hour = 1/6 hour
Then divide the distance Jack needs to cover by the time in hours he has to find how fast he needs to jog: 2 miles / 1/6 hour = 12 miles/hour
#### 12
Question: While on vacation in Bali, Thea bought a hat from a craftsman worth $70. If she gave the craftsman four $20 bills, how much change did she get?
'''
    prompt = question_raw
    answer = '''If she gave the craftsman four $20 bills, the total amount of money she gave to the craftsman is 4*$20 = $<<4*20=80>>80.
Since the hat was worth $70, the craftsman gave her change equal to $80-$70=$10
#### 10'''

    # Add special tokens for the Instruct model. The Base model does not require the following two lines.
    m = [{"role": "user", "content": prompt}, ]
    prompt = tokenizer.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
    input_ids = tokenizer(prompt)['input_ids']
    input_ids = torch.tensor(input_ids).to(device).unsqueeze(0)
    start_time = time.perf_counter()
    out = generate_vanilla_mc_is(
        model,
        input_ids,
        steps=256,
        gen_length=256,
        block_length=32,
        temperature=0.5,
        cfg_scale=0.,
        remasking='low_confidence',
        guide_steps=8,
        num_candidates=5,
        monte_carlo_num=3,
        energy_weight=0.1,
        ground_truth=answer,
        decode_fn=tokenizer.decode,
        task="gsm8k",
        accumulate_x0=True,
        accelerate=True,
    )
    end_time = time.perf_counter()
    print(f"Vanilla MC Generation time: {end_time - start_time} seconds")
    print(tokenizer.batch_decode(out[:, input_ids.shape[1]:], skip_special_tokens=False)[0])
if __name__ == '__main__':
    main()