# Single Neuron from Scratch

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![Dependencies](https://img.shields.io/badge/Dependencies-None-success)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Binary%20Classification-black)

A lightweight implementation of a single artificial neuron in pure Python, built from scratch to explore the mathematical foundations of machine learning.

The model learns to classify numerical inputs into two categories using sigmoid activation, squared error loss, and stochastic gradient descent — without external machine learning libraries.

## Features

- Single neuron with trainable weight and bias
- Sigmoid activation function
- Binary classification
- Mean squared error (MSE) reporting
- Manual gradient computation and parameter updates
- Training progress and prediction logging
- No external dependencies

## How It Works

The neuron receives a numerical input, computes a weighted sum, and applies the sigmoid activation function:

$$
z = wx + b
$$

$$
\hat{y} = \sigma(z) = \frac{1}{1 + e^{-z}}
$$

Where $x$ is the input, $w$ is the weight, $b$ is the bias, and $\hat{y}$ is the predicted output.

Outputs greater than or equal to `0.5` are classified as `1`; all other outputs are classified as `0`.

During training, the model minimizes squared error by calculating gradients and updating its parameters after each training sample. The mean squared error across samples is reported for each logged epoch.

$$
L = (\hat{y} - y)^2
$$

$$
w \leftarrow w - \eta \frac{\partial L}{\partial w}, \qquad b \leftarrow b - \eta \frac{\partial L}{\partial b}
$$

Here, $\eta$ represents the learning rate.

## Training Dataset

| Input | Target |
|------:|-------:|
| 1 | 0 |
| 2 | 0 |
| 3 | 0 |
| 7 | 1 |
| 9 | 1 |
| 11 | 1 |

The default configuration uses an initial weight of `0.2`, an initial bias of `0.0`, a learning rate of `0.1`, and `1000` training epochs.

## Project Structure

```text
number-neuron-train-py/
├── main.py       # Entry point, dataset, and training configuration
├── neuron.py     # Neuron model and forward pass
├── trainer.py    # Training loop, gradients, and metrics
├── .gitignore
└── README.md
```

## Getting Started

**Requirements:** Python 3.9 or later. No additional packages are required.

```bash
git clone https://github.com/TymurShashok/number-neuron-train-py.git
cd number-neuron-train-py
python main.py
```

## Example Output

```text
=== Epoch  900 | Loss: 0.0033 | Acc: 100.0% (6/6) ===
Weight: 1.1611 | Bias: -5.5639
-------------------------------------------------------
In:  1 | Target: 0 | Out: 0.0121 | Pred: 0 [OK]
In:  2 | Target: 0 | Out: 0.0376 | Pred: 0 [OK]
In:  3 | Target: 0 | Out: 0.1110 | Pred: 0 [OK]
In:  7 | Target: 1 | Out: 0.9285 | Pred: 1 [OK]
In:  9 | Target: 1 | Out: 0.9925 | Pred: 1 [OK]
In: 11 | Target: 1 | Out: 0.9993 | Pred: 1 [OK]
```

The reported accuracy measures performance on the training samples, not on an independent test dataset.

## Purpose

This project is an educational exploration of how learning works at the level of an individual neuron. It focuses on understanding forward propagation, activation functions, loss functions, and gradient-based optimization without relying on high-level abstractions.

## Author

**Tymur Shashok** — [GitHub](https://github.com/TymurShashok)
