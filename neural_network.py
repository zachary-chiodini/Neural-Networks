from numpy import exp, float64, mean, multiply, ndarray, sqrt, square
from numpy.random import randn


class Module:

    @staticmethod
    def activation(x: float64 | ndarray) -> float64 | ndarray:
        """The Standard Logistic Function"""
        return 1.0 / (1.0 + exp(-x))

    @staticmethod
    def activation_derivative(x: ndarray) -> ndarray:
        """Derivative of The Standard Logistic Function"""
        return exp(-x) / square(1.0 + exp(-x))

    @staticmethod
    def error(x: ndarray, y: ndarray) -> float64:
        """Mean Squared Error"""
        return mean(square(x - y))

    @staticmethod
    def error_gradient(x: ndarray, y: ndarray) -> ndarray:
        """Gradient of Mean Squared Error with Respect to y"""
        return 2 * (x - y) / len(x)


class PerceptronLayer(Module):

    def __init__(self, inputs: int, outputs: int, next: PerceptronLayer | None = None,
                 prev: PerceptronLayer | None = None):
        """
        Args:
            inputs: Number of inputs, including bias
        """
        xavier_scaling_factor = sqrt(2.0 / (inputs + outputs))
        self.output: ndarray
        self.weights = randn(inputs, outputs) * xavier_scaling_factor

    def learn(self, input_matrix: ndarray, expected_output: ndarray,
              rate: float64 = 1.0, tolerance: float = 0.01) -> None:
        """Perceptron Learning Algorithm"""
        self.forward_propagate(input_matrix)
        while self.error(self.output, expected_output) > tolerance:
            error_gradient = self.error_gradient(self.output, expected_output)
            self._back_propagate(input_matrix, error_gradient, rate)
            self.forward_propagate(input_matrix)

    def forward_propagate(self, input_matrix: ndarray) -> ndarray:
        """
        Args:
            input_matrix: NumPy array with 1.0 column prepended to account for biases
        """
        self.output = self.activation(input_matrix @ self.weights)
        return self.output

    def _back_propagate(self, input_matrix: ndarray, error_gradient: ndarray,
                        learning_rate: float64) -> None:
        weight_gradient = input_matrix.transpose() @ multiply(
            self.activation_derivative(input_matrix @ self.weights), error_gradient)
        self.weights -= learning_rate * weight_gradient
