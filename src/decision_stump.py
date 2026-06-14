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
            P = np.array([1 / m] * m)

        best_error = float("inf")

        for fi in range(d):
            # print(f"feature {features.columns[fi]}:")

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
                # print("   numerical")
                uvalues.sort()
                thresholds = [(a + b) / 2.0 for a, b in zip(uvalues, uvalues[1:])]
                # print(f"   {len(thresholds)} valid thresholds")

                for threshold in thresholds:
                    for pol in [1, -1]:
                        if pol == 1:
                            pred = np.where(X[:, fi] <= threshold, -1, 1)
                        else:
                            pred = np.where(X[:, fi] <= threshold, 1, -1)

                        error = np.sum(P[pred != y])

                        if error < best_error:
                            best_error = error
                            self.feature_index = fi
                            self.threshold = threshold
                            self.polarity = pol
                            self.is_numeric = True

            else:
                # print("   categorical")
                # print(f"   {len(uvalues)} sets")

                for category in uvalues:
                    for pol in [1, -1]:
                        if pol == 1:
                            pred = np.where(X[:, fi] == category, -1, 1)
                        else:
                            pred = np.where(X[:, fi] == category, 1, -1)

                        error = np.sum(P[pred != y])

                        if error < best_error:
                            best_error = error
                            self.feature_index = fi
                            self.threshold = category
                            self.polarity = pol
                            self.is_numeric = False

        print("Fitting complete")
        print(
            f"Feature selected: {features.columns[self.feature_index]} - threshold {self.threshold}"
        )
