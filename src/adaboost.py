"""AdaBoost ensemble implementation from scratch."""

import numpy as np
from src.decision_stump import DecisionStump


class AdaBoost:
    """AdaBoost classifier ensemble with decision stumps as weak learners."""

    def __init__(self, n_estimators=50, verbose=False):
        """
        Parameters
        ----------
        n_estimators : int, default=50
            The maximum number of estimators (rounds) at which boosting is terminated.
        verbose : bool, default=False
            Whether to print progress during fitting.
        """
        self.n_estimators = n_estimators
        self.verbose = verbose
        self.stumps = []
        self.weights = []

    def fit(self, features, targets):
        """Fit the AdaBoost ensemble.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Training features.
        targets : array-like of shape (n_samples,)
            Training labels in {-1, +1}.
        """
        X = np.asarray(features)
        y = np.asarray(targets)
        m, d = X.shape

        self.stumps = []
        self.weights = []

        P = np.ones(m) / m  # Uniform distribution

        for t in range(self.n_estimators):
            stump = DecisionStump()
            stump.fit(X, y, P, verbose=self.verbose)

            # Weak learner weighted error
            predictions = stump.predict(X)
            error = np.sum(P[predictions != y])

            # Perfect weka learner found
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

            if self.verbose:
                print(
                    f"Iteration {t + 1}/{self.n_estimators} - Stump Error: {error:.4f} - Stump Weight: {weight:.4f}"
                )

    def predict(self, X, n_estimators=None):
        """Predict classes for X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input features.
        n_estimators : int, optional
            Number of estimators (stumps) to use for prediction. If None,
            uses all trained estimators.

        Returns
        -------
        predictions : np.ndarray of shape (n_samples,) with values in {-1, +1}
        """
        X = np.asarray(X)
        m = X.shape[0]

        # Use only the first N stumps if specified
        # (useful to evaluate error on different number of learners without
        # having to train multiple adaboost redundant instances)
        n_stumps = len(self.stumps)
        if n_estimators is not None:
            n_stumps = min(n_estimators, n_stumps)

        final_predictions = np.zeros(m)
        for stump, weight in zip(self.stumps[:n_stumps], self.weights[:n_stumps]):
            final_predictions += weight * stump.predict(X)

        return np.sign(final_predictions)
