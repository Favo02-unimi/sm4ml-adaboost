"""Decision Stump (single split tree) weak learner."""

import numpy as np


class DecisionStump:
    """A decision stump classifier that splits features on a single threshold.

    Supports both numeric features (using <= split) and categorical features (using == split).
    """

    def __init__(self):
        self.feature_index = None
        self.threshold = None
        self.polarity = None  # Polarity of split: what left leaf returns (-1 or +1)
        self.is_numeric = None

    def fit(self, features, targets, P=None, verbose=False):
        """Fit the decision stump on the weighted training data.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Training features.
        targets : array-like of shape (n_samples,)
            Training labels in {-1, +1}.
        P : array-like of shape (n_samples,), optional
            Sample weights. If None, uniform weights are used.
        verbose : bool, default=False
            Whether to print information about the selected feature and threshold.
        """
        if verbose:
            print("Fitting decision stump...")

        X = np.asarray(features)
        y = np.asarray(targets)

        assert len(X) == len(y), f"Length mismatch: features={len(X)}, targets={len(y)}"
        m, d = X.shape

        # Default to uniform distribution if weights not provided
        if P is None:
            P = np.ones(m) / m
        else:
            P = np.asarray(P)

        best_error = float("inf")

        for fi in range(d):
            values = X[:, fi]

            try:  # Try to cast to float. If success, treat feature as numeric
                nvalues = values.astype(float)
                is_numeric = True
                values = nvalues
            except ValueError, TypeError:  # Fall back to string categories
                values = values.astype(str)
                is_numeric = False

            uvalues = np.unique(values)

            if is_numeric:
                uvalues.sort()
                thresholds = (uvalues[:-1] + uvalues[1:]) / 2.0

                if len(thresholds) == 0:
                    thresholds = uvalues

                for threshold in thresholds:
                    for pol in (1, -1):
                        pred = np.where(values <= threshold, -pol, pol)
                        error = np.sum(P[pred != y])

                        if error < best_error:
                            best_error = error
                            self.feature_index = fi
                            self.threshold = threshold
                            self.polarity = pol
                            self.is_numeric = True

            else:
                for category in uvalues:
                    for pol in (1, -1):
                        pred = np.where(values == category, -pol, pol)
                        error = np.sum(P[pred != y])

                        if error < best_error:
                            best_error = error
                            self.feature_index = fi
                            self.threshold = category
                            self.polarity = pol
                            self.is_numeric = False

        if verbose:
            feature_name = (
                features.columns[self.feature_index]
                if hasattr(features, "columns")
                else f"#{self.feature_index}"
            )
            print(
                f"Fitting complete. Feature selected: {feature_name} - threshold {self.threshold}"
            )

    def predict(self, X):
        """Predict classes for input data X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input features.

        Returns
        -------
        predictions : np.ndarray of shape (n_samples,) with values in {-1, +1}
        """
        X = np.asarray(X)
        values = X[:, self.feature_index]

        if self.is_numeric:
            values = values.astype(float)
            if self.polarity == 1:
                return np.where(values <= self.threshold, -1, 1)
            else:
                return np.where(values <= self.threshold, 1, -1)
        else:
            values = values.astype(str)
            if self.polarity == 1:
                return np.where(values == self.threshold, -1, 1)
            else:
                return np.where(values == self.threshold, 1, -1)
