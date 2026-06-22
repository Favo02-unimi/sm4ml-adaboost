"""Full binary decision tree predictor from scratch."""

import numpy as np


def weighted_gini(y_left, y_right):
    """Combined Gini impurity of a split, weighted by subset size.

    Parameters:
        y_left (np.ndarray): Labels routed to the left child.
        y_right (np.ndarray): Labels routed to the right child.

    Returns:
        impurity (float): Weighted Gini impurity of the split.
    """

    def gini(y):
        if len(y) == 0:
            return 0.0
        p = np.sum(y == 1) / len(y)
        return 2.0 * p * (1.0 - p)

    return (len(y_left) * gini(y_left) + len(y_right) * gini(y_right)) / (
        len(y_left) + len(y_right)
    )


class Node:
    """A single node in the decision tree.

    Leaves have ``left`` and ``right`` set to ``None``.
    Internal nodes store the best ``feature_index``, ``threshold``, and ``is_numeric``.
    """

    def __init__(self):
        self.label = None  # Majority label at this node
        self.feature_index = None
        self.threshold = None
        self.is_numeric = None  # Split uses <= (numeric) or == (categorical)
        self.left = None  # <= threshold for numeric, == threshold for categorical
        self.right = None  # > threshold for numeric, != threshold for categorical


class DecisionTree:
    """Full binary decision tree classifier.

    A depth-1 tree is equivalent to a DecisionStump.
    Deeper trees recursively apply the same logic at each node, keeping weights of each data point uniform.
    Supports numeric features (``<=`` split) and categorical features (``==`` split).
    """

    def __init__(self, max_depth=None, verbose=False):
        """
        Parameters:
            max_depth (int or None): Maximum depth of the tree. ``None`` means unlimited.
            verbose (bool): Whether to print each node split during fitting.
        """
        self.max_depth = max_depth
        self.verbose = verbose
        self.root = None

    def fit(self, features, targets):
        """Fit the decision tree by recursive exhaustive search over features and thresholds.

        Parameters:
            features (array-like): Training features of shape ``(n_samples, n_features)``.
            targets (array-like): Training labels in {-1, +1} of shape ``(n_samples,)``.
        """
        if self.verbose:
            print("Fitting decision tree...")

        X = np.asarray(features)
        y = np.asarray(targets, dtype=int)

        assert len(X) == len(y), f"Length mismatch: features={len(X)}, targets={len(y)}"

        self.root = self.build(X, y, depth=0)

        if self.verbose:
            print("Fitting complete.")

    def predict(self, features):
        """Predict class labels for input samples.

        Parameters:
            features (array-like): Input features of shape ``(n_samples, n_features)``.

        Returns:
            predictions (np.ndarray): Predicted labels in {-1, +1} of shape ``(n_samples,)``.
        """
        assert self.root is not None, "Tree not trained yet"
        X = np.asarray(features)
        return np.array([self.traverse(x, self.root) for x in X])

    def build(self, X, y, depth):
        """Recursively build the tree for data subset (X, y) at the given depth.

        Parameters:
            X (np.ndarray): Feature matrix for the current subset.
            y (np.ndarray): Labels for the current subset.
            depth (int): Current depth in the tree.

        Returns:
            node (Node): Root of the (sub-)tree for this subset.
        """
        node = Node()
        node.label = 1 if np.sum(y == 1) >= np.sum(y == -1) else -1

        # Stopping criteria: pure node, max depth reached, or too few samples
        if (
            len(np.unique(y)) == 1
            or (self.max_depth is not None and depth >= self.max_depth)
            or len(y) < 2
        ):
            return node

        m, d = X.shape
        best_impurity = float("inf")

        for fi in range(d):
            values = X[:, fi]

            try:  # Try to cast to float. If successful treat feature as numeric
                values = values.astype(float)
                is_numeric = True
            except ValueError, TypeError:  # Fall back to string categories
                values = values.astype(str)
                is_numeric = False

            uvalues = np.unique(values)

            if is_numeric:
                if len(uvalues) < 2:
                    continue
                uvalues.sort()
                thresholds = (uvalues[:-1] + uvalues[1:]) / 2.0

                for threshold in thresholds:
                    mask = values <= threshold
                    imp = weighted_gini(y[mask], y[~mask])

                    if imp < best_impurity:
                        best_impurity = imp
                        node.feature_index = fi
                        node.threshold = threshold
                        node.is_numeric = True

                        if self.verbose:
                            print(
                                f"Depth {depth}: split on feature #{fi} at {threshold:.4f} (impurity: {imp:.4f})"
                            )

            else:
                for category in uvalues:
                    mask = values == category
                    imp = weighted_gini(y[mask], y[~mask])

                    if imp < best_impurity:
                        best_impurity = imp
                        node.feature_index = fi
                        node.threshold = category
                        node.is_numeric = False

                        if self.verbose:
                            print(
                                f"Depth {depth}: split on feature #{fi} == '{category}' (impurity: {imp:.4f})"
                            )

        # No valid split found: remain a leaf
        if node.feature_index is None:
            return node

        values = X[:, node.feature_index]
        if node.is_numeric:
            mask = values.astype(float) <= node.threshold
        else:
            mask = values.astype(str) == node.threshold

        node.left = self.build(X[mask], y[mask], depth + 1)
        node.right = self.build(X[~mask], y[~mask], depth + 1)

        return node

    def traverse(self, x, node):
        """Traverse the tree for a single sample and return its leaf label.

        Parameters:
            x (np.ndarray): A single feature vector.
            node (Node): The current node being visited.

        Returns:
            label (int): Predicted label in {-1, +1}.
        """
        if node.left is None:
            return node.label

        val = x[node.feature_index]
        if node.is_numeric:
            goes_left = float(val) <= node.threshold
        else:
            goes_left = str(val) == node.threshold

        return self.traverse(x, node.left if goes_left else node.right)
