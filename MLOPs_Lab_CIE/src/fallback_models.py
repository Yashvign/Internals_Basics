from __future__ import annotations

import numpy as np


class LinearRegression:
    def __init__(self, fit_intercept=True):
        self.fit_intercept = fit_intercept
        self.coef_ = None

    def get_params(self):
        return {"fit_intercept": self.fit_intercept}

    def fit(self, x, y):
        matrix = np.asarray(x, dtype=float)
        if self.fit_intercept:
            matrix = np.column_stack([np.ones(len(matrix)), matrix])
        self.coef_ = np.linalg.lstsq(matrix, np.asarray(y, dtype=float), rcond=None)[0]
        return self

    def predict(self, x):
        matrix = np.asarray(x, dtype=float)
        if self.fit_intercept:
            matrix = np.column_stack([np.ones(len(matrix)), matrix])
        return matrix @ self.coef_


class RandomForestRegressor:
    def __init__(self, n_estimators=200, random_state=42):
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.models = []

    def get_params(self):
        return {"n_estimators": self.n_estimators, "random_state": self.random_state}

    def fit(self, x, y):
        rng = np.random.default_rng(self.random_state)
        self.models = []
        x_array = np.asarray(x, dtype=float)
        y_array = np.asarray(y, dtype=float)
        sample_count = len(x_array)
        for _ in range(self.n_estimators):
            rows = rng.integers(0, sample_count, sample_count)
            cols = np.sort(
                rng.choice(
                    x_array.shape[1],
                    size=max(1, x_array.shape[1] - 1),
                    replace=False,
                )
            )
            model = LinearRegression().fit(x_array[rows][:, cols], y_array[rows])
            self.models.append((cols, model))
        return self

    def predict(self, x):
        x_array = np.asarray(x, dtype=float)
        predictions = [model.predict(x_array[:, cols]) for cols, model in self.models]
        return np.mean(predictions, axis=0)

