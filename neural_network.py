from types import SimpleNamespace
from typing import List

from numpy import exp, float64, mean, multiply, ndarray, sqrt, square
from numpy.random import randn


class Module:

    @staticmethod
    def error(x: ndarray, y: ndarray) -> float64:
        """Mean Squared Error"""
        return mean(square(x - y))

    @staticmethod
    def error_gradient(x: ndarray, y: ndarray) -> ndarray:
        """Gradient of Mean Squared Error with Respect to y"""
        return 2 * (x - y) / len(x)


class PerceptronLayer(Module):

    def __init__(self, inputs: int, outputs: int, prev: PerceptronLayer | None = None):
        """
        Args:
            inputs: Number of inputs, including the bias node
        """
        xavier_scaling_factor = sqrt(2.0 / (inputs + outputs))
        self.output: ndarray
        self.prev = prev
        self.weights = randn(inputs, outputs) * xavier_scaling_factor

    @staticmethod
    def activation(x: float64 | ndarray) -> float64 | ndarray:
        """The Standard Logistic Function"""
        return 1.0 / (1.0 + exp(-x))

    @staticmethod
    def activation_derivative(x: ndarray) -> ndarray:
        """Derivative of The Standard Logistic Function"""
        return exp(-x) / square(1.0 + exp(-x))

    def learn(self, input_matrix: ndarray, expected_output: ndarray,
              rate: float64 = 1.0, tolerance: float = 0.01) -> None:
        """
        Args:
            input_matrix: NumPy array with 1.0 column prepended to account for biases
        """
        self.forward_propagate(input_matrix)
        while self.error(self.output, expected_output) > tolerance:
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

    def __init__(self, *number_of_nodes_per_layer: int):
        number_of_layers = len(number_of_nodes_per_layer)
        if number_of_layers < 2:
            raise ValueError(f"{self.__class__.__name__} must have at least two "
                             "layers: input and output.")
        number_of_perceptron_layers = number_of_layers - 1
        self.layers: List[PerceptronLayer] = []
        prev_layer = None
        for i in range(number_of_perceptron_layers):
            inputs = number_of_nodes_per_layer[i]
            outputs = number_of_nodes_per_layer[i + 1]
            perceptron_layer = PerceptronLayer(inputs, outputs, prev_layer)
            self.layers.append(perceptron_layer)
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
        while self.error(model_output, expected_output) > tolerance:
            upstream_error = self.error_gradient(expected_output, model_output)
            for layer in reversed(self.layers):
                upstream_error = layer.adjust_weights(
                    layer.prev.output, upstream_error, rate)
            model_output = self.forward_propagate(input_matrix)
