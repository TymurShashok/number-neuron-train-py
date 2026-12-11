from neuron import Neuron


def train(neuron: Neuron, inputs: list[int], targets: list[int], learning_rate: float = 0.1, epochs: int = 1000, ) -> None:
    
    for epoch in range(epochs):
        correct = 0
        total_loss = 0.0

        for x, target in zip(inputs, targets):
            result = neuron.predict(x)

            error = result - target
            loss = error ** 2
            d_sigmoid = result * (1.0 - result)

            gradient_weight = 2.0 * error * d_sigmoid * x
            gradient_bias = 2.0 * error * d_sigmoid

            prediction = 1 if result >= 0.5 else 0
            if prediction == target:
                correct += 1

            total_loss += loss

            neuron.weight -= learning_rate * gradient_weight
            neuron.bias -= learning_rate * gradient_bias

        average_loss = total_loss / len(inputs)
        accuracy = (correct / len(inputs)) * 100

        if epoch % 100 == 0:
            print(f"\n=== Epoch {epoch:4d} | Loss: {average_loss:.4f} | Acc: {accuracy:5.1f}% ({correct}/{len(inputs)}) ===")
            print(f"Weight: {neuron.weight:.4f} | Bias: {neuron.bias:.4f}")
            print("-" * 55)

            for x, target in zip(inputs, targets):
                output = neuron.predict(x)
                pred = 1 if output >= 0.5 else 0
                status = "OK" if pred == target else "ERR"

                print(f"In: {x:2d} | Target: {target} | Out: {output:.4f} | Pred: {pred} [{status}]")
