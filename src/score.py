import numpy as np


DISCOUNT = 1.0 / np.log2(np.arange(2, 12))
IDCG = np.r_[0.0, np.cumsum(DISCOUNT)]
POOL_METRICS = (
    "pool_recall_at_100", "oracle_ndcg_at_10", "coverage", "hit_coverage",
)


def pool_path(args, hours):
    return str(args.data_dir / f"{args.prefix}_{hours}.parquet")


def copy_features(rows, names, destination):
    for index, name in enumerate(names):
        destination[:, index] = np.ma.filled(rows.pop(name), np.nan)


def evaluate_batch(rows, names, models, request_ids, n):
    size = len(request_ids)
    group = np.searchsorted(request_ids, rows["request_id"])
    if np.any(group >= size) or np.any(request_ids[group] != rows["request_id"]):
        raise ValueError("В пуле есть request_id без записи в requests")
    target = rows["target"]
    position = rows["original_position"]
    counts = np.bincount(group, minlength=size)
    starts = np.cumsum(counts) - counts
    original_rank = np.arange(len(group)) - starts[group]
    hits = np.bincount(group, weights=target, minlength=size).astype(np.int64)
    ideal = IDCG[np.minimum(n, 10)]
    result = {
        "pool_recall_at_100": np.bincount(
            group, weights=target * (original_rank < 100), minlength=size
        ) / n,
        "oracle_ndcg_at_10": IDCG[np.minimum(hits, 10)] / ideal,
        "coverage": counts > 0,
        "hit_coverage": hits > 0,
    }
    x = np.empty((len(group), len(names)), dtype=np.float32)
    copy_features(rows, names, x)
    for model_name, (model, count) in models.items():
        order = np.arange(len(group))
        if len(x):
            scores = model.predict(x[:, :count], prediction_type="RawFormulaVal", thread_count=4)
            order = np.lexsort((position, -scores, group))
        reordered = target[order]
        top10 = original_rank < 10
        dcg = np.bincount(
            group[top10], weights=reordered[top10] * DISCOUNT[original_rank[top10]],
            minlength=size,
        )
        result[f"{model_name}_ndcg_at_10"] = dcg / ideal
        result[f"{model_name}_recall_at_100"] = np.bincount(
            group, weights=reordered * (original_rank < 100), minlength=size
        ) / n
    return result
