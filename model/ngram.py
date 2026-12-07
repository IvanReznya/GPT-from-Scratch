from collections import Counter, defaultdict
import math


class NGram:
    def __init__(self, order, vocab_size, alpha=0.1):
        if order not in (2, 3) or alpha <= 0:
            raise ValueError('order must be 2 or 3; alpha must be positive')
        self.order, self.vocab_size, self.alpha = order, vocab_size, alpha
        self.counts = defaultdict(Counter)

    def fit(self, tokens):
        self.counts.clear()
        for i, target in enumerate(tokens):
            for size in range(min(i, self.order - 1) + 1):
                self.counts[tuple(tokens[i-size:i])][target] += 1
        return self

    def nll(self, context, target):
        context = tuple(context[-(self.order - 1):])
        while context and context not in self.counts:
            context = context[1:]
        counts = self.counts.get(context, {})
        return math.log(sum(counts.values()) + self.alpha * self.vocab_size) - math.log(counts.get(target, 0) + self.alpha)

    def loss(self, tokens):
        if len(tokens) < 3:
            raise ValueError('Need at least three tokens')
        return sum(self.nll(tokens[max(0, i-self.order+1):i], tokens[i]) for i in range(2, len(tokens))) / (len(tokens)-2)

    def state(self):
        return dict(order=self.order, vocab_size=self.vocab_size, alpha=self.alpha,
                    counts=dict(self.counts))

    @classmethod
    def from_state(cls, state):
        model = cls(state['order'], state['vocab_size'], state['alpha'])
        model.counts.update(state['counts'])
        return model
