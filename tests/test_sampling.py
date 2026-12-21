import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from aime24.utils import extract_aime_answer, is_correct_minerva
from llada.extract_fn import gsm8k_extract, pooled_output
from qwen.generate import generate, _visible
from qwen.utils.reward import compute_sequence_log_probability, compute_srt_reward
from qwen.utils.tasks.gpqa import parse_answer_gpqa
from qwen_vllm.generate import generate as vgenerate


class Tokens:
    eos_token_id = None
    pad_token_id = None

    def decode(self, ids, **kwargs):
        return ''.join(str(int(i)) for i in ids if int(i) != self.eos_token_id)

    def encode(self, text, **kwargs):
        return list(map(int, text))


class Sampling(unittest.TestCase):
    def test_actual_budget(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        model = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=24, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            eos_token_id=None, pad_token_id=None, bos_token_id=1)).eval()
        original = model.generate
        counts = []

        def count(ids, **kwargs):
            out = original(ids, **kwargs)
            counts.append(len(ids) * (out.size(1) - ids.size(1)))
            return out

        for width, k, budget in [(8, 1, 24), (2, 3, 132), (3, 2, 66)]:
            counts.clear()
            with patch.object(model, 'generate', count):
                out = generate(model, str, torch.tensor([[1]]), Tokens(), 8, width,
                               3, k, None, 0.7, 0.1, True, model)
            self.assertEqual(out.size(1), 9)
            self.assertEqual(sum(counts), budget)

    def test_vllm_variable_lengths(self):
        tok = Tokens()
        tok.eos_token_id = 9
        calls = []

        def fake(prompt_token_ids, sampling_params, **kwargs):
            calls.append((len(prompt_token_ids), sampling_params.max_tokens))
            values = [[1, 9], [2, 3]] if len(calls) == 1 else [[4]] * len(prompt_token_ids)
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=x)]) for x in values]

        with patch.dict(sys.modules, {'vllm': SimpleNamespace(SamplingParams=SimpleNamespace)}):
            with patch('torch.multinomial', return_value=torch.tensor([0])):
                out = vgenerate(None, str, torch.tensor([[0]]), tok, 3, 2, 2, 2,
                                None, 1., .1, vllm_model=SimpleNamespace(generate=fake))
        self.assertEqual(calls, [(2, 2), (2, 1)])
        self.assertEqual(out.tolist(), [[0, 1, 9]])

    def test_conditional_ratio(self):
        ids = torch.tensor([[0, 1, 2, 3, 0]])
        logits = torch.zeros(1, 4, 4)

        def score():
            return compute_sequence_log_probability(
                None, ids, 3, logits, temperature=.5, lengths=torch.tensor([1]))[0].item()

        base = score()
        logits[0, 1, 2] = 20
        logits[0, 3, 0] = 20
        self.assertEqual(score(), base)
        logits[0, 2, 3] = 1
        self.assertAlmostEqual(score(), torch.log_softmax(torch.tensor([0., 0., 0., 2.]), 0)[3].item())

    def test_stops(self):
        tok = Tokens()
        tok.pad_token_id = 0
        tok.eos_token_id = 9
        self.assertEqual(_visible(torch.tensor([1, 2, 3, 4]), tok, ['4', '23']), ('1', 3, 'stop'))
        self.assertEqual(_visible(torch.tensor([1, 9, 0]), tok, []), ('1', 2, 'eos'))
        self.assertEqual(_visible(torch.tensor([1, 0, 2]), tok, []), ('1', 2, 'pad'))

    def test_answers(self):
        for i in range(1000):
            text = f'Answer: {i}'
            self.assertEqual(extract_aime_answer(text), str(i))
            self.assertEqual(is_correct_minerva(text, str(i)), (True, str(i)))
        self.assertIsNone(extract_aime_answer('no answer'))
        votes = ['Answer: 540'] * 19 + ['Answer: 541']
        rewards, _ = compute_srt_reward(extract_aime_answer, votes, [[v] for v in votes])
        self.assertEqual(rewards, [[1.]] * 19 + [[0.]])
        self.assertEqual(parse_answer_gpqa('a B and D'), 'B')
        self.assertIsNone(parse_answer_gpqa('abc'))
        self.assertIsNone(gsm8k_extract('nothing...', 'flexible'))
        self.assertEqual(gsm8k_extract('value 7.', 'flexible'), '7')

    def test_pool(self):
        path = torch.tensor([[1, 17]])
        samples = [[19], [18]]
        self.assertEqual(pooled_output(path, 1, samples, [None, '18']).tolist(), [[1, 18]])
        self.assertIs(pooled_output(path, 1, samples, [None, None]), path)
        self.assertEqual(path.tolist(), [[1, 17]])

    def test_path_and_same_pool_ablation(self):
        from llada.ets import generate_vanilla_mc
        for global_vote, expected in [(False, 17), (True, 18)]:
            # Each round draws a block and then completes that block.
            batches = iter([[18, 18], [18, 18], [17, 19], [17, 19]])

            def step(*args, **kwargs):
                values = next(batches)
                return torch.tensor([[1] + [v]*4 for v in values]), None

            with patch("llada.ets.substep_generate", side_effect=step), \
                    patch("torch.multinomial", return_value=torch.tensor([0])):
                result = generate_vanilla_mc(
                    SimpleNamespace(device="cpu"), torch.tensor([[1]]),
                    steps=4, gen_length=4, block_length=1, guide_steps=2,
                    num_candidates=2, monte_carlo_num=1, accumulate_x0=True,
                    global_vote=global_vote, decode_fn=lambda ids, **kw: str(ids[0]))
            self.assertEqual(result[0, -1].item(), expected)

    def test_fixed_candidates(self):
        votes = torch.tensor([[1, 8]]*16 + [[1, 7]]*14)
        with patch("qwen.generate._sample", return_value=votes) as sample, patch(
            "torch.multinomial", return_value=torch.tensor([15])
        ) as select:
            result = generate(None, str, torch.tensor([[0]]), Tokens(), 2, 2, 30, 1, [], 1., .1)
            sample.assert_called_once()
            weights = select.call_args.args[0]
            self.assertLess(weights[16:].sum().item(), .00004)
            self.assertEqual(result.tolist(), [[0, 1, 8]])

    def test_special_stop(self):
        tok = Tokens()
        tok.all_special_tokens = ["<end>"]
        tok.convert_tokens_to_ids = lambda token: 8
        tok.decode = lambda ids, **kw: "".join(str(i) for i in ids if i != 8)
        self.assertEqual(_visible(torch.tensor([1, 8, 3]), tok, ["<end>"]), ("1", 2, "eos"))

    def test_terminal_block_skips_proposal(self):
        tok = Tokens()
        tok.eos_token_id = 9
        tok.pad_token_id = 0
        with patch("qwen.generate._sample", return_value=torch.tensor([[9, 0], [9, 0]])) as sample:
            out = generate(object(), str, torch.tensor([[1]]), tok, 6, 2, 2, 3,
                           None, .7, .1, True, object())
        sample.assert_called_once()
        self.assertEqual(out.tolist(), [[1, 9]])

    def test_math_and_missing_numbers(self):
        from llada.ets import generate_vanilla_mc
        for task in ("math500", "math", "gsm8k"):
            with patch("llada.ets.substep_generate", return_value=(torch.tensor([[1, 2]]), None)), \
                    patch("llada.ets.math_extract", return_value="2") as extract:
                result = generate_vanilla_mc(
                    SimpleNamespace(device="cpu"), torch.tensor([[1]]),
                    steps=1, gen_length=1, block_length=1, guide_steps=1,
                    num_candidates=1, monte_carlo_num=1, accumulate_x0=True,
                    task=task, decode_fn=lambda ids, **kw: "no numbers")
                self.assertEqual(extract.called, task != "gsm8k")
                self.assertEqual(result.tolist(), [[1, 2]])

    def test_sampled_pad_and_batch_padding(self):
        tok = Tokens()
        tok.pad_token_id = 0
        tok.eos_token_id = 9
        for ids, expected in [([1, 0, 2], ('1', 2, 'pad')), ([1, 9, 0], ('1', 2, 'eos'))]:
            self.assertEqual(_visible(torch.tensor(ids), tok, []), expected)
        tok.pad_token_id = 9
        self.assertEqual(_visible(torch.tensor([1, 9, 9]), tok, []), ('1', 2, 'eos'))

    def test_sampled_pad_changes_weight(self):
        tok = Tokens()
        tok.pad_token_id = 0
        tok.eos_token_id = 9

        def model(ids, **kwargs):
            logits = torch.zeros(len(ids), 2, 3)
            logits[0, 0, 0] = 2.
            logits[1, 1, 0] = 50.
            return SimpleNamespace(logits=logits)

        def proposal(ids, **kwargs):
            return SimpleNamespace(logits=torch.zeros(len(ids), 2, 3))

        batches = [torch.tensor([[1], [1]]), torch.tensor([[0, 1], [0, 1]]),
                   torch.tensor([[0], [0]])]
        with patch("qwen.generate._sample", side_effect=batches), patch(
                "torch.multinomial", return_value=torch.tensor([0])) as select:
            out = generate(model, str, torch.tensor([[1]]), tok, 3, 1, 2, 1,
                           None, 1., .1, True, proposal)
        ratio = 3 * torch.tensor([2., 0., 0.]).softmax(0)[0]
        self.assertAlmostEqual(select.call_args_list[0].args[0][0].item(),
                               (ratio / (1 + ratio)).item(), places=6)
        self.assertEqual(out.tolist(), [[1, 1]])

    def test_path_weights(self):
        from llada.ets_is import substep_generate
        states = []

        def model(ids, past_key_values=None, **kwargs):
            cached = past_key_values is not None
            logits = torch.zeros(*ids.shape, 2)
            if not cached:
                states.append(ids.clone())
                logits[:, 1:, 0] = torch.tensor([3., 2., 1.])
            return SimpleNamespace(logits=logits, past_key_values=(1,))

        x = torch.tensor([[1, 7, 7, 7]])
        with patch('llada.ets_is.gumbel_max_sample',
                   side_effect=lambda logits, temperature, **kw: torch.zeros_like(logits[..., 0], dtype=torch.long)):
            out, ratio = substep_generate(model, x[:, :1], x, 3, 0, 3, 3, 3, 0, 1,
                                          x != 7, temperature=.5, mask_id=7, use_proposal=True)
        self.assertEqual([row.tolist()[0] for row in states],
                         [[1, 7, 7, 7], [1, 0, 7, 7], [1, 0, 0, 7]])
        # Both remaining draws compete in step two. Step three redraws the last one.
        expected = (torch.tensor([4., 2., 2.], dtype=torch.float64).sigmoid()*2).log().sum()
        self.assertAlmostEqual(ratio[0], expected.item())
        self.assertEqual(out.tolist(), [[1, 0, 0, 0]])

    def test_llada_cached_rollouts(self):
        from llada.model.configuration_llada import LLaDAConfig
        from llada.model.modeling_llada import LLaDAModelLM
        from llada.ets_is import generate_vanilla_mc_is
        torch.manual_seed(7)
        config = LLaDAConfig(
            d_model=16, n_heads=2, n_kv_heads=2, n_layers=2, mlp_ratio=2,
            vocab_size=128, embedding_size=128, max_sequence_length=32,
            rope=True, block_type='llama', activation_type='silu',
            mask_token_id=127, pad_token_id=0, eos_token_id=1)
        model = LLaDAModelLM(config, init_params=True).eval()
        prompt = torch.tensor([[1, 2]])
        for width in (2, 8):
            result = generate_vanilla_mc_is(
                model, prompt, steps=8, gen_length=8, block_length=width,
                temperature=.7, guide_steps=2, num_candidates=2,
                monte_carlo_num=2, mask_id=127, accelerate=True)
            self.assertEqual(result.shape, (1, 10))
            self.assertTrue(torch.equal(result[:, :2], prompt))
