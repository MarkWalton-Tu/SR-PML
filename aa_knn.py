import numpy as np
from sklearn.neighbors import NearestNeighbors


class AA_KNN:
    def __init__(self, k=1):
        self.k = k
        self.model = NearestNeighbors(n_neighbors=k, algorithm='brute', n_jobs=-1)
        self.train_X = None
        self.train_Y = None

    def fit(self, train_X, train_Y):
        self.train_X = np.array(train_X)
        self.train_Y = np.array(train_Y)
        if self.train_X.shape[0] != self.train_Y.shape[0]:
            raise ValueError("train_X and train_Y must have the same number of samples")
        self.model.fit(self.train_X)

    def predict(self, test_X):
        test_X = np.array(test_X)
        if test_X.shape[1] != self.train_X.shape[1]:
            raise ValueError("test_X must have the same number of features as training data")

        distances, inds = self.model.kneighbors(test_X)

        sigma = np.mean(distances) + 1e-8
        weights = np.exp(-distances**2 / sigma**2)

        weights_expanded = weights[:, :, np.newaxis]
        neighbor_labels = self.train_Y[inds]

        weighted_sum = np.sum(weights_expanded * neighbor_labels, axis=1)
        weight_sum = np.sum(weights, axis=1, keepdims=True)

        Y_hat = weighted_sum / weight_sum

        return Y_hat

    def __str__(self):
        return f"AA_KNN_K={self.k}"
