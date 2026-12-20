from catboost import CatBoost, CatBoostRanker


class QuerySoftMaxRanker(CatBoostRanker):
    # Общая оценка передаёт prediction_type явно.
    predict = CatBoost.predict
