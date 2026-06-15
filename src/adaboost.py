"""AdaBoost implementation from scratch."""

import numpy as np


from src.decision_stump import DecisionStump


class AdaBoost:
    def __init__(self, n_estimators=50):
        self.n_estimators = n_estimators
        self.stumps = []
        self.weights = []

    def fit(self, features, targets):
        X = np.asarray(features)
        y = np.asarray(targets)
        m, d = X.shape

        P = np.ones(m) / m  # uniform distribution

        for t in range(self.n_estimators):
            stump = DecisionStump()
            stump.fit(X, y, P)

            predictions = stump.predict(X)
            error = np.sum(P[predictions != y])

            if error == 0.0 or error == 1.0:
                print(
                    f"Iteration {t + 1}: Perfect weak learner ({error}). Stopping early."
                )
                break

            if error >= 0.5:
                print(
                    f"Iteration {t + 1}: Weak learner error is >= 0.5 ({error:.4f}). Stopping early."
                )
                break

            weight = 0.5 * np.log((1.0 - error) / error)

            # pred == y, exp(-alpha * 1) -> shrinks weight (got it right)
            # pred != y, exp(-alpha * -1) -> expands weight (got it wrong)
            exponent = -weight * y * predictions
            P = P * np.exp(exponent.astype(float))
            P = P / np.sum(P)  # normalize

            self.stumps.append(stump)
            self.weights.append(weight)

            print(
                f"Iteration {t + 1}/{self.n_estimators} completed - Stump error: {error:.4f} - Stump weight: {weight:.4f}"
            )

    def predict(self, X):
        X = np.asarray(X)
        m = X.shape[0]

        final_predictions = np.zeros(m)

        for stump, alpha in zip(self.stumps, self.weights):
            final_predictions += alpha * stump.predict(X)

        return np.sign(final_predictions)
