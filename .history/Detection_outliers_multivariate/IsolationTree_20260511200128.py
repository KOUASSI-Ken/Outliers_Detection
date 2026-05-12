import numpy as np
from .IsolationTreeNode import IsolationTreeNode


class IsolationTree:
    """This class builds an Isolation Tree and computes the path length
    needed to isolate a point in the dataset.
    """

    def __init__(self, max_depth):
        self.max_depth = max_depth
        self.root = None

    def fit(self, X):
        """Calls _build to create the entire tree starting from the root."""
        # ERROR FIXED: was self.build() → should be self._build() (private method convention)
        self.root = self._build(X, depth=0)
        return self

    def _build(self, X, depth):
        """Constructs a node, calls itself to construct the children, and so on."""
        node = IsolationTreeNode()
        node.size = len(X)

        # Stop condition: max depth reached or only one point left
        if depth >= self.max_depth or len(X) <= 1:
            node.is_leaf = True
            return node

        # Choose a random feature (column index)
        n_features = X.shape[1]
        node.feature = np.random.randint(0, n_features)

        # Extract values of this feature
        col = X[:, node.feature]
        col_min, col_max = col.min(), col.max()

        # If all the points have the same value on this feature → leaf
        if col_min == col_max:
            node.is_leaf = True
            return node

        # Choose a random threshold between the min and the max
        node.threshold = np.random.uniform(col_min, col_max)

        # Separation of points
        left_mask = col < node.threshold    # For values smaller than threshold
        right_mask = ~left_mask             # For values greater or equal to threshold

        # Recursion on left and right subsets
        node.left = self._build(X[left_mask], depth + 1)
        node.right = self._build(X[right_mask], depth + 1)

        return node

    def path_length(self, x):
        """Calculates the number of splits needed to isolate a point."""
        return self._path(x, self.root, current_depth=0)

    def _path(self, x, node, current_depth):
        """Traverses the tree until a leaf is reached.

        Args:
            x: The point to isolate (1D array)
            node: Current node being visited
            current_depth: Number of splits already performed

        Returns:
            Estimated total path length to isolate x
        """
        if node.is_leaf:
            # If the node is a leaf, estimate the remaining path using _c()
            return current_depth + self._c(node.size)

        # At each step, compare the feature value to the threshold and go left or right
        if x[node.feature] < node.threshold:
            return self._path(x, node.left, current_depth + 1)
        else:
            return self._path(x, node.right, current_depth + 1)

    # ERROR FIXED: _c() was indented inside _path() making it unreachable as a method.
    # It must be a proper method of IsolationTree at class level.
    def _c(self, n):
        """Estimates the number of splits remaining using the number of remaining points.
        Based on the average path length of a Binary Search Tree of size n.
        (Liu et al. 2008 — original Isolation Forest paper)
        """
        if n <= 1:
            return 0
        if n == 2:
            return 1
        H = np.log(n - 1) + 0.5772156649  # Natural log + Euler-Mascheroni constant
        return 2 * H - (2 * (n - 1) / n)