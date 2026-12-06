"""Tiny 2 -> 8 -> 1 sigmoid MLP built on the scalar `Value` engine."""

from engine import Value


class Layer:
    def __init__(self, n_in, n_out, weights, biases):
        # weights: list of n_out lists of n_in floats; biases: list of n_out floats
        self.W = [[Value(w) for w in row] for row in weights]
        self.b = [Value(x) for x in biases]

    def __call__(self, x):
        outs = []
        for wi, bi in zip(self.W, self.b):
            act = bi
            for wij, xj in zip(wi, x):
                act = act + wij * xj
            outs.append(act.sigmoid())
        return outs

    def parameters(self):
        params = []
        for row in self.W:
            params.extend(row)
        params.extend(self.b)
        return params


class MLP:
    def __init__(self, w1, b1, w2, b2):
        self.layer1 = Layer(2, 8, w1, b1)
        self.layer2 = Layer(8, 1, w2, b2)

    def __call__(self, x):
        x = [Value(v) if not isinstance(v, Value) else v for v in x]
        h = self.layer1(x)
        out = self.layer2(h)
        return out[0]

    def parameters(self):
        return self.layer1.parameters() + self.layer2.parameters()


def bce_loss(prediction, target):
    """Binary cross-entropy for a single example; `prediction` is a Value
    already passed through sigmoid (so it is clamped into (0, 1)) and
    `target` is a plain Python float, 0.0 or 1.0."""
    if target >= 0.5:
        return -(prediction.log())
    return -((1 - prediction).log())
