from dataclasses import dataclass

import numpy as np
from catboost import CatBoost

THREADS = 4


@dataclass
class Slice:
    hour: int
    queries: np.ndarray
    users: np.ndarray
    ideal_count: np.ndarray
    query: np.ndarray
    item: np.ndarray
    position: np.ndarray
    y: np.ndarray
    new: np.ndarray
    x: np.ndarray

    def prefix(self, k):
        if len(self.position) == 0 or self.position.max() <= k:
            return self
        keep = self.position <= k
        return Slice(self.hour, self.queries, self.users, self.ideal_count, self.query[keep],
                     self.item[keep], self.position[keep], self.y[keep], self.new[keep], self.x[keep])


def prediction(model, x):
    if len(x) == 0:
        return np.empty(0)
    if isinstance(model, CatBoost):
        return CatBoost.predict(model, x, prediction_type="RawFormulaVal", thread_count=THREADS)
    return model.predict(x)


def get_model_path(directory, kind):
    extension = {"lgbm": "txt", "xgb": "ubj"}.get(kind, "cbm")
    return directory / f"model.{extension}"


def load_model(path, kind):
    if kind == "lgbm":
        import lightgbm as lgb
        return lgb.Booster(model_file=str(path))
    if kind == "xgb":
        from xgboost import XGBRanker
        model = XGBRanker(n_jobs=THREADS)
        model.load_model(str(path))
        return model
    return CatBoost().load_model(str(path))
