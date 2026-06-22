"""Logistic regression classifier trained via stochastic gradient descent (SGD)."""

import numpy as np


def logistic(z):
    """Logistic function (sigma)."""
    z = np.clip(z, -500, 500)  # Clip to avoid massive numbers in e^-z
    return 1.0 / (1.0 + np.exp(-z))


class LogisticRegression:
    """Binary logistic regression trained via SGD.

    Categorical string columns are one-hot encoded.
    A bias term is handled by prepending a column of 1 to X.
    """

    def __init__(self, learning_rate=0.01, epochs=100, random_state=42, verbose=False):
        """
        Parameters:
            learning_rate (float): SGD step size (lambda).
            epochs (int): Number of full passes over the training data.
            random_state (int): Seed for shuffling the data each epoch.
        """
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.random_state = random_state
        self.weights = None
        self.schema = None  # Schema to one-hot encode features
        self.verbose = verbose

    def fit(self, features, targets):
        """Fit the model via SGD on training data.

        Parameters:
            features (array-like): Training features of shape ``(n_samples, n_features)``.
            targets (array-like): Training labels in {-1, +1} of shape ``(n_samples,)``.
        """
        X_raw = np.asarray(features)
        y = np.asarray(targets, dtype=float)

        self.schema = self.build_schema(X_raw)
        X = self.encode(X_raw, self.schema)
        self.weights = np.zeros(X.shape[1])
        rng = np.random.default_rng(self.random_state)

        self.loss_history = []
        for e in range(self.epochs):
            for i in rng.permutation(len(y)):
                self.weights += (
                    self.learning_rate
                    * logistic(-y[i] * (self.weights @ X[i]))
                    * y[i]
                    * X[i]
                )
            # Mean log-loss over the full training set at the end of each epoch
            margins = y * (X @ self.weights)
            loss = np.mean(np.logaddexp(0, -margins))
            self.loss_history.append(loss)
            if self.verbose:
                print(f"Loss for epoch {e:3}: {loss}")

    def predict(self, features):
        """Predict class labels for input samples.

        Parameters:
            features (array-like): Input features of shape ``(n_samples, n_features)``.

        Returns:
            predictions (np.ndarray): Predicted labels in {-1, +1} of shape ``(n_samples,)``.
        """
        X = self.encode(np.asarray(features), self.schema)
        return np.where(X @ self.weights > 0, 1, -1)

    def build_schema(self, X_raw):
        """Build an encoding schema from training data.

        Parameters:
            X_raw (np.ndarray): Training feature matrix (not necessarily one-hot encoded).

        Returns:
            schema (list[dict]): One entry per feature with keys ``type`` (numeric/categorical), ``fi``,
                and ``categories`` (only for categorical features).
        """
        schema = []
        for fi in range(X_raw.shape[1]):
            try:
                col = X_raw[:, fi].astype(float)
                mean, std = col.mean(), col.std()  # Save mean to normalize
                std = std if std > 0 else 1.0  # Constant feature: skip scaling
                schema.append({"type": "numeric", "fi": fi, "mean": mean, "std": std})
            except ValueError, TypeError:
                categories = np.unique(X_raw[:, fi].astype(str))
                schema.append(
                    {"type": "categorical", "fi": fi, "categories": categories}
                )
        return schema

    def encode(self, X_raw, schema):
        """Encode raw features according to a schema, prepending a bias column.

        Parameters:
            X_raw (np.ndarray): Raw feature matrix of shape ``(n_samples, n_features)``.
            schema (list[dict]): Encoding schema produced by ``_build_schema``.

        Returns:
            X (np.ndarray): Encoded feature matrix with bias column prepended.
        """
        cols = []
        for entry in schema:
            col = X_raw[:, entry["fi"]]
            if entry["type"] == "numeric":
                # Normalize (needed by gradient descent)
                col = (col.astype(float) - entry["mean"]) / entry["std"]
                cols.append(col.reshape(-1, 1))
            else:
                categs = entry["categories"]
                cols.append((col.astype(str)[:, None] == categs[None, :]).astype(float))
        # Prepend bias (column of 1s)
        return np.hstack([np.ones((X_raw.shape[0], 1))] + cols)
