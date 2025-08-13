from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error
from tqdm.auto import tqdm
from xgboost.callback import TrainingCallback

class TQDMCallback(TrainingCallback):
    def __init__(self, total):
        self.pbar = tqdm(total=total, desc="XGBoost", leave=True)

    def after_iteration(self, model, epoch, evals_log):
        self.pbar.update(1)
        metrics = []
        for data_name, data_metrics in evals_log.items():
            for metric_name, metric_values in data_metrics.items():
                metrics.append(f"{data_name}-{metric_name}: {metric_values[-1]:.4f}")
        self.pbar.set_postfix_str(" | ".join(metrics))
        if epoch + 1 == self.pbar.total:
            self.pbar.close()
        return False

class XGBoostModel:
    def __init__(self, 
                 n_estimators=100,
                 max_depth=6,
                 learning_rate=0.1,
                 tree_method='gpu_hist',
                 n_jobs=-1,
                 predictor='gpu_predictor',
                 early_stopping_rounds=10,
                 objective='reg:squarederror',
                 eval_metric='rmse'):
        self.early_stopping_rounds = early_stopping_rounds
        self.n_estimators = n_estimators
        self.params = dict(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            tree_method=tree_method,
            n_jobs=n_jobs,
            predictor=predictor,
            verbosity=0,
            max_bin=256,
            grow_policy="lossguide",
            objective=objective,
            eval_metric=eval_metric,
            callbacks=[TQDMCallback(n_estimators)]
        )

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        eval_set = [(X_train, y_train)]
        if X_val is not None and y_val is not None:
            eval_set.append((X_val, y_val))
            self.params['early_stopping_rounds'] = self.early_stopping_rounds

        self.model = XGBRegressor(**self.params)

        self.model.fit(
            X_train, y_train,
            eval_set=eval_set
        )

    def predict(self, X):
        return self.model.predict(X)

    def score(self, X, y):
        preds = self.predict(X)
        return mean_squared_error(y, preds)
