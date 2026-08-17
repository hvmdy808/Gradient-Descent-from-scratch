import numpy as np
import pandas as pd
import time

time_limit_in_seconds = 10.0
max_iterations = 1000000
class GDLinearRegression:
    coef_: np.ndarray = []
    intercept_: float = 0.0
    alpha: float = 0.01

    def _validate(self, features, target):
        if features.ndim != 2:
            raise ValueError("features must be a 2D array")

        if target.ndim != 1:
            raise ValueError("target must be a 1D array")

        if features.shape[0] != target.shape[0]:
            raise ValueError("features and target must have the same number of samples")

    def _converge(self, gradient: np.ndarray, iterations: int, elapsed_time: float):
        if elapsed_time >= time_limit_in_seconds:
            print('Stopped because of time')
            return True
        if iterations >= max_iterations:
            print('Stopped because of iterations')
            return True
        if np.linalg.norm(gradient) < 1e-6:  # arbitrary value, TODO: add a proper algorithm rather than a fixed limit
            print('Stopped because of norm')
            return True

        return False

    def _calc_prediction(self, features: np.ndarray, weights: np.ndarray):
        # m*n x n*1 = m*1
        return features @ weights
    def fit(
            self,
            features: np.ndarray,
            target: np.ndarray,
            alpha: float = 0.01
    ):

        self._validate(features, target)

        features = np.asarray(features)
        target = np.asarray(target)

        features = np.insert(features, 0, 1, axis=1)

        self.alpha = alpha
        # print(alpha)

        gradient = np.ones((features.shape[1]))
        weights = np.zeros((features.shape[1]))
        # print(weights.shape)
        # print(f_train.shape)
        iterations: int = 0
        start_time = time.time()
        elapsed_time = 0.0

        while not self._converge(gradient, iterations, elapsed_time):
            target_predict = self._calc_prediction(features, weights)
            m = features.shape[0]
            gradient = (1 / m) * features.T @ (target_predict - target)
            weights = weights - alpha * gradient

            # print("iteration:", iterations)
            # print("gradient:", gradient)
            # print("gradient norm:", np.linalg.norm(gradient))
            # print("weights:", weights)

            self.intercept_ = weights[0]
            self.coef_ = weights[1:]

            elapsed_time = time.time() - start_time
            iterations += 1

    def predict(self, features):
        weights = np.concatenate(([self.intercept_], self.coef_))
        # print(weights.shape)
        features = np.insert(features, 0, 1, axis=1)
        return self._calc_prediction(features, weights)

    def mse(self, actual: np.ndarray, predicted: np.ndarray):
        return sum((actual - predicted)**2) / actual.shape[0]

    def score(self, features, target):
        target_predict = self.predict(features)
        # print(target_predict.shape)
        mse = self.mse(target, target_predict)
        r2 = 1 - mse / np.var(target)
        return r2



# TODO: do not forget to add a loop to use all the alphas