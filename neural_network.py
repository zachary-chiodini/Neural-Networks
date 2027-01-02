from types import SimpleNamespace
from typing import List, Literal

from numpy import exp, float64, mean, multiply, ndarray, sqrt, square
from numpy.random import randn


ActivationFuction = Literal["sigmoid_linear_unit", "standard_logistic"]


class Module:

    @staticmethod
    def error(x: ndarray, y: ndarray) -> float64:
        """Mean Squared Error"""
        return mean(square(x - y))

    @staticmethod
    def error_gradient(x: ndarray, y: ndarray) -> ndarray:
        """Gradient of Mean Squared Error with Respect to y"""
        return 2 * (y - x) / y.size


class PerceptronLayer(Module):

    def __init__(self, activation_function: ActivationFuction, inputs: int,
                 outputs: int, prev: PerceptronLayer | None = None):
        """
        Args:
            inputs: Number of inputs, including the bias node
        """
        xavier_scaling_factor = sqrt(2.0 / (inputs + outputs))
        self.output: ndarray
        self.prev = prev
        self.select_activation = activation_function
        self.weights = randn(inputs, outputs) * xavier_scaling_factor

    @staticmethod
    def standard_logistic(x: float64 | ndarray) -> float64 | ndarray:
        return 1.0 / (1.0 + exp(-x))

    @staticmethod
    def standard_logistic_derivative(x: ndarray) -> ndarray:
        return exp(-x) / square(1.0 + exp(-x))

    @staticmethod
    def sigmoid_linear_unit(x: float64 | ndarray) -> float64 | ndarray:
        return x / (1.0 + exp(-x))

    def sigmoid_linear_unit_derivative(self, x: ndarray) -> ndarray:
        sigmoid_linear_unit = self.sigmoid_linear_unit(x)
        return sigmoid_linear_unit + (1 - sigmoid_linear_unit) / (1.0 + exp(-x))

    def activation(self, x: float64 | ndarray) -> float64 | ndarray:
        return getattr(self, self.select_activation)(x)

    def activation_derivative(self, x: ndarray) -> ndarray:
        return getattr(self, f"{self.select_activation}_derivative")(x)

    def learn(self, input_matrix: ndarray, expected_output: ndarray,
              rate: float64 = 1.0, tolerance: float = 0.01) -> None:
        """
        Args:
            input_matrix: NumPy array with 1.0 column prepended to account for biases
        """
        self.forward_propagate(input_matrix)
        while self.error(expected_output, self.output) > tolerance:
            error_gradient = self.error_gradient(expected_output, self.output)
            self.adjust_weights(input_matrix, error_gradient, rate)
            self.forward_propagate(input_matrix)

    def forward_propagate(self, input_matrix: ndarray) -> ndarray:
        """
        Args:
            input_matrix: NumPy array with 1.0 column prepended to account for biases
        """
        self.output = self.activation(input_matrix @ self.weights)
        return self.output

    def adjust_weights(self, input_matrix: ndarray, error_gradient: ndarray,
                       learning_rate: float64) -> ndarray:
        """Adjust The Weights of The Perceptron Layer"""
        activation_derivative_matrix = self.activation_derivative(
            input_matrix @ self.weights)
        local_error_gradient = multiply(activation_derivative_matrix, error_gradient)
        upstream_error_gradient = local_error_gradient @ self.weights.transpose()
        weight_gradient = input_matrix.transpose() @ local_error_gradient
        self.weights -= learning_rate * weight_gradient
        return upstream_error_gradient


class FeedForwardMultiLayerPerceptron(Module):

    PerceptronsPerLayer = tuple[ActivationFuction, int]

    def __init__(self, inputs: int, *perceptrons_per_layer: PerceptronsPerLayer):
        self.layers: List[PerceptronLayer] = []
        prev_layer = None
        for activation, outputs in perceptrons_per_layer:
            perceptron_layer = PerceptronLayer(activation, inputs, outputs, prev_layer)
            self.layers.append(perceptron_layer)
            inputs = outputs
            prev_layer = perceptron_layer

    def forward_propagate(self, input_matrix: ndarray) -> ndarray:
        for layer in self.layers:
            output_matrix = layer.forward_propagate(input_matrix)
            input_matrix = output_matrix
        return output_matrix

    def learn(self, input_matrix: ndarray, expected_output: ndarray,
              rate: float64 = 1.0, tolerance: float = 0.01) -> None:
        """
        Args:
            input matrix: NumPy array with 1.0 column prepended to account for biases
        """
        self.layers[0].prev = SimpleNamespace(output=input_matrix)
        model_output = self.forward_propagate(input_matrix)
        while self.error(expected_output, model_output) > tolerance:
            upstream_error = self.error_gradient(expected_output, model_output)
            for layer in reversed(self.layers):
                upstream_error = layer.adjust_weights(
                    layer.prev.output, upstream_error, rate)
            model_output = self.forward_propagate(input_matrix)
