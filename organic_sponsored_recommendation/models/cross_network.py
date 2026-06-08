"""DCNv2-style cross network for explicit feature interactions."""

import numpy as np


class CrossNetwork:
    """
    Explicit feature interaction layer from Deep & Cross Network v2.

    Computes high-order feature crosses efficiently:
        x_{l+1} = x_0 ⊙ (W_l @ x_l + b_l) + x_l

    Where:
    - x_0 is the input feature vector
    - ⊙ is element-wise multiplication
    - W_l, b_l are learnable parameters
    - l indexes the layer

    This captures multi-way feature interactions (e.g., query × item × user)
    without combinatorial explosion of explicit crosses.

    Args:
        input_dim: Feature dimension
        n_layers: Number of cross layers (default: 2)
        seed: Random seed for weight initialization
    """

    def __init__(self, input_dim, n_layers=2, seed=0):
        rng = np.random.default_rng(seed)
        scale = np.sqrt(2.0 / input_dim)
        self.W = [rng.normal(0, scale, (input_dim, input_dim)) * 0.01 for _ in range(n_layers)]
        self.b = [np.zeros(input_dim) for _ in range(n_layers)]
        self.n_layers = n_layers
        self.input_dim = input_dim

    def transform(self, X):
        """
        Apply cross network transformation.

        Args:
            X: Feature matrix (n_samples, input_dim)

        Returns:
            X_cross: Transformed features (n_samples, input_dim)
        """
        x0 = X.copy()
        xl = X.copy()

        for i in range(self.n_layers):
            xl = x0 * (xl @ self.W[i].T + self.b[i]) + xl

        return xl

    def get_params(self):
        """Return weights and biases for serialization."""
        return {'W': self.W, 'b': self.b, 'n_layers': self.n_layers}

    def set_params(self, params):
        """Set weights and biases from dictionary."""
        self.W = params['W']
        self.b = params['b']
        self.n_layers = params['n_layers']


def build_search_features_with_cross(X, cross_net):
    """
    Augment raw features with cross-network output.

    Args:
        X: Raw feature matrix (n_samples, n_features)
        cross_net: Fitted CrossNetwork instance

    Returns:
        X_augmented: Concatenation of raw + cross features
                     (n_samples, 2*n_features)
    """
    X_cross = cross_net.transform(X)
    return np.hstack([X, X_cross])
