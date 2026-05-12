import numpy as np
import pandas as pd
from .IsolationTree import IsolationTree


class IsolationForest:

    def __init__(self, n_estimators=100, sample_size=256, contamination=0.1):
        self.n_estimators = n_estimators    # Number of trees in the forest
        self.sample_size = sample_size      # Number of points sampled per tree
        self.contamination = contamination  # Expected proportion of outliers in the data
        self.trees = []
        self.threshold_ = None

    def fit(self, X):
        """Builds all the isolation trees on random subsamples of X,
        then computes the anomaly score threshold based on contamination.
        """
        X = np.array(X)
        self.trees = []

        max_depth = int(np.ceil(np.log2(self.sample_size)))

        # In this loop we choose random subsamples to build each isolation tree
        for _ in range(self.n_estimators):
            # ERROR FIXED: np.random.choice() call had misplaced parenthesis.
            # Was: np.random.choice(len(X)), size=... → SyntaxError
            # Fix: all arguments inside the same function call
            indices = np.random.choice(len(X), size=min(self.sample_size, len(X)), replace=False)
            X_sample = X[indices]

            # We create and store the isolation tree
            tree = IsolationTree(max_depth=max_depth)
            tree.fit(X_sample)
            self.trees.append(tree)

        # ERROR FIXED: score_samples() and threshold_ were inside the for loop
        # (wrong indentation), so the threshold was recalculated at every iteration
        # and only 1 tree was ever built. They must be OUTSIDE the loop.

        # Calculate the threshold after ALL trees are built
        scores = self.score_samples(X)
        self.threshold_ = np.percentile(scores, 100 * (1 - self.contamination))

        return self

    def score_samples(self, X):
        """Assign an anomaly score to each point.
        A score close to 1 means the point is likely an outlier.
        A score close to 0.5 means the point is likely normal.
        """
        # ERROR FIXED: score_samples() and predict() were nested inside fit()
        # (wrong indentation), making them completely unreachable from outside the class.
        # They must be proper methods at class level.

        X = np.array(X)
        c_n = IsolationTree(0)._c(self.sample_size)  # Global normalization factor
        scores = []

        for x in X:
            # For each point x, we pass it through each tree;
            # each tree gives a path length, and we calculate the average of the lengths.
            avg_depth = np.mean([tree.path_length(x) for tree in self.trees])

            # Score formula: shorter path = easier to isolate = higher anomaly score
            score = 2 ** (-avg_depth / c_n)
            scores.append(score)

        return np.array(scores)

    def predict(self, X):
        """Predicts whether each point is normal or an outlier.

        Returns:
            1  = normal point
            -1 = outlier (anomaly)
        """
        # ERROR FIXED: parameter was lowercase 'x' but score_samples() uses uppercase 'X'
        # Was: def predict(self, x) → NameError when calling score_samples(X)
        # Fix: renamed to X for consistency
        scores = self.score_samples(X)

        # Points with score above the threshold are classified as outliers (-1)
        return np.where(scores >= self.threshold_, -1, 1)