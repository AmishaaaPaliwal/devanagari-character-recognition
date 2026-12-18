"""Classic (pre-deep-learning) classifiers from Bishop Ch 4-5."""
import numpy as np

from .config import NUM_CLASSES


def one_hot(y, k=NUM_CLASSES):
    """1-of-K coding (Bishop Ch 5): row n has a single 1 in column y_n."""
    T = np.zeros((len(y), k), dtype=np.float64)
    T[np.arange(len(y)), y] = 1.0
    return T


def add_bias(X):
    """Prepend a column of ones so the bias w0 is part of W (augmented notation)."""
    return np.hstack([np.ones((X.shape[0], 1)), X])


class LeastSquaresClassifier:
    """Least squares for classification (Bishop Ch 5).

    Targets: 1-of-K vectors T (N x K).  Model: y(x) = W^T phi(x).
    Solution (regularised normal equations, Bishop Eq. 4.27):
        W = (lambda*I + Phi^T Phi)^(-1) Phi^T T
    lambda = 0 gives the plain pseudo-inverse solution W = Phi^+ T.
    Prediction: the class whose output y_k(x) is largest.
    """

    def __init__(self, lam=0.0):
        self.lam = lam

    def fit(self, X, y):
        Phi = add_bias(X)
        T = one_hot(y)
        if self.lam == 0:
            # Moore-Penrose pseudo-inverse solution (works even if Phi^T Phi is singular,
            # e.g. the always-background border pixels are constant columns)
            self.W = np.linalg.lstsq(Phi, T, rcond=None)[0]
        else:
            A = Phi.T @ Phi + self.lam * np.eye(Phi.shape[1])
            self.W = np.linalg.solve(A, Phi.T @ T)
        return self

    def decision_function(self, X):
        return add_bias(X) @ self.W

    def predict(self, X):
        return self.decision_function(X).argmax(1)

    def score(self, X, y):
        return float((self.predict(X) == y).mean())
