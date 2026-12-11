import math

class Neuron:
    def __init__(self, weight: float = 0.2, bias: float = 0.0) -> None:
        self.weight = weight
        self.bias = bias

    def predict(self, x: float) -> float:
        z = self.weight * x + self.bias
        return 1.0 / (1.0 + math.exp(-z))