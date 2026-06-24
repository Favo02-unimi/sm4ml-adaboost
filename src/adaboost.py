"""AdaBoost ensemble implementation from scratch."""

import numpy as np
from src.decision_stump import DecisionStump


class AdaBoost:
    """AdaBoost classifier using decision stumps as weak learners."""

    def __init__(self, n_estimators=50, verbose=False):
        """
        Parameters:
            n_estimators (int): Maximum number of boosting rounds.
            verbose (bool): Whether to print progress during fitting.
        """
        self.n_estimators = n_estimators
        self.verbose = verbose
        self.stumps = []
        self.weights = []
        self.stumps_errors = []  # History for evaluation
        self.sample_weights = []  # History for evaluation

    def fit(self, features, targets):
        """Fit the AdaBoost ensemble on weighted training data.

        Parameters:
            features (array-like): Training features of shape ``(n_samples, n_features)``.
            targets (array-like): Training labels in {-1, +1} of shape ``(n_samples,)``.
        """
        X = np.asarray(features)
        y = np.asarray(targets)
        m, d = X.shape

        self.stumps = []
        self.weights = []
        self.stumps_errors = []
        self.sample_weights = []

        P = np.ones(m) / m  # Uniform initial distribution

        for t in range(self.n_estimators):
            self.sample_weights.append(P.copy())
            stump = DecisionStump()
            stump.fit(X, y, P, verbose=self.verbose)

            # Weak learner weighted error
            predictions = stump.predict(X)
            error = np.sum(P[predictions != y])

            # Perfect weka learner found: boosting is not needed
            assert not (error == 0.0 or error == 1.0), (
                f"Perfect weak learner (error={error}). Boosting not needed, use stump on {stump.feature_index} with threshold {stump.threshold}"
            )

            # Weak learner performs worse than random, stop
            if error >= 0.5:
                if self.verbose:
                    print(
                        f"Iteration {t + 1}: Weak learner error >= 0.5 (error={error:.4f}). Stopping early."
                    )
                break

            weight = 0.5 * np.log((1.0 - error) / error)
            exponent = -weight * y * predictions
            P = P * np.exp(exponent.astype(float))
            P = P / np.sum(P)

            self.stumps.append(stump)
            self.weights.append(weight)
            self.stumps_errors.append(error)

            if self.verbose:
                print(
                    f"Iteration {t + 1}/{self.n_estimators} - Stump Error: {error:.4f} - Stump Weight: {weight:.4f}"
                )

    def predict(self, X, n_estimators=None):
        """Predict class labels for input samples.

        Parameters:
            X (array-like): Input features of shape ``(n_samples, n_features)``.
            n_estimators (int, optional): Number of stumps to use. Defaults to all trained stumps.

        Returns:
            predictions (np.ndarray): Predicted labels in {-1, +1} of shape ``(n_samples,)``.
        """
        X = np.asarray(X)
        m = X.shape[0]

        # Use only the first n_estimators stumps if specified
        # (avoids retraining when evaluating at different ensemble sizes)
        n_stumps = len(self.stumps)
        if n_estimators is not None:
            n_stumps = min(n_estimators, n_stumps)

        final_predictions = np.zeros(m)
        for stump, weight in zip(self.stumps[:n_stumps], self.weights[:n_stumps]):
            final_predictions += weight * stump.predict(X)

        predictions = np.sign(final_predictions)
        predictions[predictions == 0.0] = 1.0  # 0.0 goes to +1
        return predictions
