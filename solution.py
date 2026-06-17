import math
import random
import sys
from dataclasses import dataclass


RADIUS = 5.0


def is_inside_circle(x: float, y: float) -> int:
    return int(x * x + y * y <= RADIUS * RADIUS)


def point_to_features(x: float, y: float) -> list[float]:
    return [
        x / RADIUS,
        y / RADIUS,
        (x * x + y * y) / (RADIUS * RADIUS),
    ]


def generate_data(count: int, seed: int = 42) -> list[tuple[list[float], int]]:
    random.seed(seed)
    data = []

    for _ in range(count):
        x = random.uniform(-7.0, 7.0)
        y = random.uniform(-7.0, 7.0)
        data.append((point_to_features(x, y), is_inside_circle(x, y)))

    for index in range(max(16, count // 20)):
        angle = 2.0 * math.pi * index / max(16, count // 20)
        x = RADIUS * math.cos(angle)
        y = RADIUS * math.sin(angle)
        data.append((point_to_features(x, y), 1))

    return data


def sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)

    z = math.exp(value)
    return z / (1.0 + z)


@dataclass
class NeuralNetwork:
    input_size: int = 3
    hidden_size: int = 8
    learning_rate: float = 0.03

    def __post_init__(self) -> None:
        self.hidden_weights = [
            [random.uniform(-0.5, 0.5) for _ in range(self.input_size)]
            for _ in range(self.hidden_size)
        ]
        self.hidden_biases = [0.0 for _ in range(self.hidden_size)]
        self.output_weights = [random.uniform(-0.5, 0.5) for _ in range(self.hidden_size)]
        self.output_bias = 0.0

    def forward(self, features: list[float]) -> tuple[list[float], float]:
        hidden_outputs = []

        for neuron_index in range(self.hidden_size):
            total = self.hidden_biases[neuron_index]
            for feature_index in range(self.input_size):
                total += self.hidden_weights[neuron_index][feature_index] * features[feature_index]
            hidden_outputs.append(math.tanh(total))

        output_total = self.output_bias
        for neuron_index in range(self.hidden_size):
            output_total += self.output_weights[neuron_index] * hidden_outputs[neuron_index]

        return hidden_outputs, sigmoid(output_total)

    def predict_probability(self, x: float, y: float) -> float:
        _, probability = self.forward(point_to_features(x, y))
        return probability

    def predict(self, x: float, y: float) -> int:
        return int(self.predict_probability(x, y) >= 0.5)

    def train(self, data: list[tuple[list[float], int]], epochs: int = 50) -> None:
        for _ in range(epochs):
            random.shuffle(data)

            for features, target in data:
                hidden_outputs, prediction = self.forward(features)
                output_error = prediction - target

                old_output_weights = self.output_weights[:]

                for neuron_index in range(self.hidden_size):
                    gradient = output_error * hidden_outputs[neuron_index]
                    self.output_weights[neuron_index] -= self.learning_rate * gradient

                self.output_bias -= self.learning_rate * output_error

                for neuron_index in range(self.hidden_size):
                    hidden_error = output_error * old_output_weights[neuron_index]
                    tanh_derivative = 1.0 - hidden_outputs[neuron_index] ** 2
                    hidden_delta = hidden_error * tanh_derivative

                    for feature_index in range(self.input_size):
                        gradient = hidden_delta * features[feature_index]
                        self.hidden_weights[neuron_index][feature_index] -= self.learning_rate * gradient

                    self.hidden_biases[neuron_index] -= self.learning_rate * hidden_delta


def evaluate(model: NeuralNetwork, data: list[tuple[list[float], int]]) -> float:
    correct = 0

    for features, target in data:
        x = features[0] * RADIUS
        y = features[1] * RADIUS
        correct += int(model.predict(x, y) == target)

    return correct / len(data)


def read_point_from_input() -> tuple[float, float] | None:
    text = sys.stdin.read().strip()
    if not text:
        return None

    parts = text.split()
    if len(parts) != 2:
        raise ValueError("Input must contain exactly two numbers: x y")

    return float(parts[0]), float(parts[1])


def main() -> None:
    random.seed(42)

    point = read_point_from_input()

    train_data = generate_data(5_000, seed=1)
    test_data = generate_data(1_000, seed=2)

    model = NeuralNetwork()
    model.train(train_data)

    if point is None:
        accuracy = evaluate(model, test_data)
        print(f"Test accuracy: {accuracy:.2%}")
        demo_points = [(0, 0), (3, 4), (5, 0), (6, 0), (-2, 4)]
        print("Demo predictions:")
        for x, y in demo_points:
            print(f"x={x:>4}, y={y:>4} -> {model.predict(x, y)}")
        return

    x, y = point
    print(model.predict(x, y))


if __name__ == "__main__":
    main()
