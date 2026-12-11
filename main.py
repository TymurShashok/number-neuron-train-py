from neuron import Neuron
from trainer import train


def main() -> None:
    neuron = Neuron(weight=0.2, bias=0.0)
    inputs = [1, 2, 3, 7, 9, 11]
    targets = [0, 0, 0, 1, 1, 1]

    train(neuron=neuron, inputs=inputs, targets=targets, learning_rate=0.1, epochs=1000,)

if __name__ == "__main__":
    main()
