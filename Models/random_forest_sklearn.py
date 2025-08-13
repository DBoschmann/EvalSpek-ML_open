from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from tqdm.auto import tqdm

class RandomForestModel:
    def __init__(self, n_estimators=100, max_depth=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.model = RandomForestRegressor(
            n_estimators=1,  # Start with 1, we'll increment
            max_depth=max_depth,
            warm_start=True,
            n_jobs=-1
        )

    def fit(self, X_train, y_train):
        for i in tqdm(range(1, self.n_estimators + 1), desc="RandomForest", leave=True):
            self.model.n_estimators = i
            self.model.fit(X_train, y_train)

    def predict(self, X):
        return self.model.predict(X)

    def score(self, X, y):
        preds = self.predict(X)
        return mean_squared_error(y, preds)  # RMSE