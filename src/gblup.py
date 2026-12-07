import numpy as np

class GBLUP:
    def __init__(self, heritability: float = 0.5, lambda_param: float = None):
        self.h2 = heritability
        if lambda_param is not None:
            self.lambda_param = lambda_param
        else:
            self.lambda_param = (1.0 - heritability) / max(heritability, 1e-4)
        self.mu = 0.0
        self.alpha = None
        self.train_idx = None
        self.G = None

    def fit(self, G: np.ndarray, y_train: np.ndarray, train_idx: np.ndarray):
        self.G = G
        self.train_idx = np.asarray(train_idx)
        y_tr = np.asarray(y_train, dtype=np.float32)
        self.mu = float(np.mean(y_tr))
        y_c = y_tr - self.mu

        G_tr = G[np.ix_(self.train_idx, self.train_idx)]
        n_tr = len(self.train_idx)
        A = G_tr + self.lambda_param * np.eye(n_tr, dtype=np.float32)
        self.alpha = np.linalg.solve(A, y_c)
        return self

    def predict(self, test_idx: np.ndarray) -> np.ndarray:
        test_idx = np.asarray(test_idx)
        G_test_tr = self.G[np.ix_(test_idx, self.train_idx)]
        g_hat = np.dot(G_test_tr, self.alpha)
        return self.mu + g_hat
