import numpy as np


class DecisionStump:
    def __init__(self):
        self.feature_index = None
        self.threshold = None
        self.polarity = None  # what left leaf should return (-1 or +1)
        self.is_numeric = None

    # features, targets, sample weights
    def fit(self, features, targets, P=None):
        print("Fitting...")

        X = np.asarray(features)
        y = np.asarray(targets)

        # m = dataset size, d = num of features
        assert len(X) == len(y)
        m, d = X.shape

        # uniform distribution
        if P is None:
            P = np.ones(m) / m
        else:
            P = np.asarray(P)

        best_error = float("inf")

        for fi in range(d):
            values = X[:, fi]

            # check if feature is numerical or categorical by trying to cast to float
            # TODO: maybe one-hot encoding to avoid that?
            try:
                nvalues = values.astype(float)
                is_numeric = True
                values = nvalues
            except ValueError, TypeError:
                values = values.astype(str)
                is_numeric = False

            uvalues = np.unique(values)

            if is_numeric:
                uvalues.sort()
                thresholds = (uvalues[:-1] + uvalues[1:]) / 2.0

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

        print("Fitting complete")
        feature_name = (
            features.columns[self.feature_index]
            if hasattr(features, "columns")
            else f"#{self.feature_index}"
        )
        print(f"Feature selected: {feature_name} - threshold {self.threshold}")

    def predict(self, X):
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
