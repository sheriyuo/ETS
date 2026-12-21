"""Weight current LLaDA candidates using optional historical votes."""
from collections import Counter

import torch


class Guidance:
    def __init__(self, cached, global_vote):
        self.cached = cached
        self.global_vote = global_vote
        self.answers = []
        self.samples = []

    def select(self, candidates, samples, answers, log_weights, energy_weight):
        if energy_weight <= 0:
            raise ValueError("energy_weight must be positive")
        if not answers:
            answers = [None] * len(samples)
        if self.global_vote:
            self.samples.extend(samples)
        if self.cached or self.global_vote:
            self.answers.extend(answers)
        counts = Counter(a for a in (self.answers if self.cached else answers) if a)
        winner, count = counts.most_common(1)[0] if counts else (None, 0)
        if count == 1 and len(counts) > 1:
            winner = None
        rewards = [float(winner is not None and a == winner) for a in answers]
        logits = torch.tensor(log_weights, dtype=torch.float32, device=candidates.device)
        logits += logits.new_tensor(rewards) / energy_weight
        probs = logits.reshape(len(candidates), -1).logsumexp(1).softmax(0)
        index = torch.multinomial(probs, 1).item() if len(candidates) > 1 else 0
        return candidates[index:index+1].clone()

    def finish(self, path, prompt_length):
        if self.global_vote:
            counts = Counter(a for a in self.answers if a)
            if counts:
                winner = counts.most_common(1)[0][0]
                path = path.clone()
                path[0, prompt_length:] = path.new_tensor(self.samples[self.answers.index(winner)])
        return path
