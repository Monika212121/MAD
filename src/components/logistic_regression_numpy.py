"""Logistic Regression from scratch with batch gradient descent."""
import numpy as np


def sigmoid(linear_score):
    # sigmoid(z) = 1 / (1 + e^(-z)); clipping z avoids overflow
    return 1 / (1 + np.exp(-np.clip(linear_score, -500, 500)))


class LogisticRegressionNumpy:
    def __init__(self, lr=0.2, n_iter=100000, l2=1.0):
        self.lr = lr
        self.n_iter = n_iter
        self.l2 = l2                      # lambda: penalises large weights

    def failure_probability(self, X):
        # p = sigmoid(X.w + b)
        return sigmoid(X @ self.weights + self.bias)

    def predict_proba(self, X):
        # two columns [P(healthy), P(failure)], same shape as scikit-learn
        p = self.failure_probability(X)
        return np.column_stack([1 - p, p])

    def loss(self, X, y, sample_weights):
        # Loss = -(1/N) * sum( s * [y*log(p) + (1-y)*log(1-p)] ) + (lambda/2N) * sum(w^2)
        num_samples = len(y)
        p = np.clip(self.failure_probability(X), 1e-12, 1 - 1e-12)
        log_likelihood = y * np.log(p) + (1 - y) * np.log(1 - p)
        cross_entropy = -np.mean(sample_weights * log_likelihood)
        l2_penalty = self.l2 * np.sum(self.weights ** 2) / (2 * num_samples)
        return (cross_entropy + l2_penalty)

    def gradients(self, X, y, sample_weights):
        # dLoss/dw = (1/N) * [X^T.(s*(p-y)) + lambda*w]
        # dLoss/db = (1/N) * sum(s*(p-y))
        num_samples = len(y)
        weighted_errors = sample_weights * (self.failure_probability(X) - y)

        weight_gradient = (X.T @ (weighted_errors) + self.l2 * self.weights) / num_samples

        bias_gradient = np.mean(weighted_errors)

        return weight_gradient, bias_gradient


    def fit(self, X, y):
        num_samples, num_features = X.shape
        num_failures = y.sum()
        num_healthy = num_samples - num_failures

        # class weight = N / (2 * number of samples in that class)
        failure_weight = num_samples / (2 * num_failures)
        healthy_weight = num_samples / (2 * num_healthy)
        sample_weights = np.where(y == 1, failure_weight, healthy_weight)

        self.weights = np.zeros(num_features)
        self.bias = 0.0
        self.loss_history = []

        # Gradient descent: w = w - lr * dLoss/dw, b = b - lr * dLoss/db
        for iteration in range(self.n_iter):
            weight_gradient, bias_gradient = self.gradients(X, y, sample_weights)
            self.weights -= self.lr * weight_gradient
            self.bias -= self.lr * bias_gradient

            if iteration % 100 == 0:
                self.loss_history.append(self.loss(X, y, sample_weights))

        return self