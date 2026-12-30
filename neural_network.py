from abc import ABC, abstractmethod

from numpy import exp, float64, mean, multiply, ndarray, sqrt, square
from numpy.random import randn


class Module(ABC):

    @staticmethod
    def error(x: ndarray, y: ndarray) -> float64:
        """Mean Squared Error"""
        return mean(square(x - y))

    @staticmethod
    def error_gradient(x: ndarray, y: ndarray) -> ndarray:
        """Gradient of Mean Squared Error with Respect to y"""
        return 2 * (x - y) / len(x)

    @abstractmethod
    def output(self, input_matrix: ndarray) -> ndarray:
        pass

    @abstractmethod
    def learn(self, input_matrix: ndarray, expected_output: ndarray, rate: float64,
              tolerance: float) -> None:
        pass


class PerceptronLayer(Module):

    def __init__(self, inputs: int, outputs: int):
        """
        Args:
            inputs: Number of inputs, including bias
        """
        self.weights = randn(inputs, outputs) * sqrt(2.0 / (inputs + outputs))

    @staticmethod
    def activation(x: float64) -> float64:
        """The Standard Logistic Function"""
        return 1.0 / (1.0 + exp(-x))

    @staticmethod
    def derivative(x: float64) -> float64:
        """Derivative of The Standard Logistic Function"""
        return exp(-x) / square(1.0 + exp(-x))

    def learn(self, input_matrix: ndarray, expected_output: ndarray,
              rate: float64 = 1.0, tolerance: float = 0.01) -> None:
        """Perceptron Learning Algorithm"""
        model_output = self.output(input_matrix)
        while self.error(model_output, expected_output) > tolerance:
            self._back_propagate(
                input_matrix, self.error_gradient(model_output, expected_output), rate)
            model_output = self.output(input_matrix)

    def output(self, input_matrix: ndarray) -> ndarray:
        """
        Args:
            input_matrix: NumPy array with 1.0 column prepended to account for biases
        """
        return self.activation(input_matrix @ self.weights)

    def _back_propagate(self, input_matrix: ndarray, error_gradient: ndarray,
                        learning_rate: float64) -> None:
        # Perceptron Backpropagation
        weight_gradient = input_matrix.transpose() @ multiply(
            self.derivative(input_matrix @ self.weights), error_gradient)
        self.weights -= learning_rate * weight_gradient
