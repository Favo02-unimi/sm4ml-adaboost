import numpy as np


class DecisionStump:
    def __init__(self):
        pass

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

        for fi in range(d):
            print(f"feature {features.columns[fi]}:")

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
                print("   numerical")
                uvalues.sort()
                thresholds = [(a + b) / 2.0 for a, b in zip(uvalues, uvalues[1:])]
                print(f"   {len(thresholds)} valid thresholds")
                for threshold in thresholds:
                    print(threshold)
            else:
                print("   categorical")
                print(f"   {len(uvalues)} sets")
