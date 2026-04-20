import numpy as np
from core.decision_tree import DecisionTree
from collections import Counter

class RandomForest:
    """
    Custom Implementation of a Random Forest Classifier.
    Demonstrates Bagging (Bootstrap Aggregating) and feature randomness.
    """
    def __init__(self, n_trees=10, max_depth=10, min_samples_split=2, n_features=None):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.n_features = n_features
        self.trees = []

    def fit(self, X, y):
        self.trees = []
        for _ in range(self.n_trees):
            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                n_features=self.n_features
            )
            # Create a bootstrap sample
            X_sample, y_sample = self._bootstrap_samples(X, y)
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)

    def _bootstrap_samples(self, X, y):
        n_samples = X.shape[0]
        idxs = np.random.choice(n_samples, n_samples, replace=True)
        return X[idxs], y[idxs]

    def _most_common_label(self, y):
        counter = Counter(y)
        return counter.most_common(1)[0][0]

    def predict(self, X):
        # Gather predictions from each tree
        predictions = np.array([tree.predict(X) for tree in self.trees])
        # Transpose to get predictions per sample: [n_trees, n_samples] -> [n_samples, n_trees]
        tree_preds = np.swapaxes(predictions, 0, 1)
        # Final prediction is the majority vote
        predictions = np.array([self._most_common_label(pred) for pred in tree_preds])
        return predictions
