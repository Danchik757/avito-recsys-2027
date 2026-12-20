import argparse
import csv
import resource
import sys
from pathlib import Path
from time import perf_counter

import duckdb
import numpy as np
from catboost import CatBoostClassifier, CatBoostError

from rank import QuerySoftMaxRanker
from score import POOL_METRICS, copy_features, evaluate_batch, pool_path


MODELS = ("classifier", "querysoftmax", "yetirank")
KS = (100, 300, 500)
BATCH_SIZE = 1000


def report(stage, started):
    units = 1024 ** 2 if sys.platform == "darwin" else 1024
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / units
    print(f"{stage} · {perf_counter() - started:.2f} с · пик RSS процесса {peak:.1f} МиБ",
          flush=True)


def numeric_features(db, path):
    excluded = {"position", "target", "n", "label", "labels", "id"}
    schema = db.execute("DESCRIBE SELECT * FROM read_parquet(?)", [path]).fetchall()
    numeric = ("INT", "FLOAT", "DOUBLE", "DECIMAL", "REAL", "BIGNUM", "HUGEINT")
    return ("position",) + tuple(
        name for name, kind, *_ in schema
        if name.lower() not in excluded
        and not name.lower().endswith("_id")
        and any(kind.startswith(prefix) for prefix in (*numeric, "UINT", "TINYINT",
                                                        "SMALLINT", "BIGINT", "BOOLEAN"))
    )


def feature_sql(names):
    columns = []
    for name in names:
        quoted = '"' + name.replace('"', '""') + '"'
        columns.append(f"{quoted}::FLOAT AS {quoted}")
    return ", ".join(columns)


def training_data(db, paths, k, names):
    # Первый диапазон массива содержит смешанные группы для обеих ranking loss.
    group_counts = """
        SELECT request_id, count(*) AS size, min(target) = 0 AND max(target) = 1 AS mixed
        FROM read_parquet(?) WHERE position <= ? GROUP BY request_id
    """
    counts = [
        db.execute(f"""
            SELECT coalesce(sum(size), 0), coalesce(sum(size) FILTER (WHERE mixed), 0)
            FROM ({group_counts})
        """, [path, k]).fetchone()
        for path in paths
    ]
    total = sum(size for size, _ in counts)
    mixed = sum(size for _, size in counts)
    x = np.empty((total, len(names)), dtype=np.float32, order="F")
    y = np.empty(total, dtype=np.uint8)
    groups = np.empty(mixed, dtype=np.int64)
    mixed_offset, other_offset, group_offset = 0, mixed, 0
    for path, (size, mixed_size) in zip(paths, counts):
        if not size:
            continue
        rows = db.execute(f"""
            WITH query_stats AS ({group_counts})
            SELECT {feature_sql(names)}, target::UTINYINT AS target,
                   dense_rank() OVER (ORDER BY request_id) AS group_no
            FROM read_parquet(?) JOIN query_stats USING (request_id)
            WHERE position <= ?
            ORDER BY mixed DESC, request_id, position, item_id
        """, [path, k, path, k]).fetchnumpy()
        y_values = rows.pop("target")
        group_no = rows.pop("group_no")
        end = mixed_offset + mixed_size
        tail_end = other_offset + size - mixed_size
        for index, name in enumerate(names):
            column = np.ma.filled(rows.pop(name), np.nan)
            x[mixed_offset:end, index] = column[:mixed_size]
            x[other_offset:tail_end, index] = column[mixed_size:]
        y[mixed_offset:end] = y_values[:mixed_size]
        y[other_offset:tail_end] = y_values[mixed_size:]
        if mixed_size:
            groups[mixed_offset:end] = group_offset + group_no[:mixed_size]
            group_offset = int(groups[mixed_offset:end].max())
        mixed_offset, other_offset = end, tail_end
    return x, y, groups


def yetirank_loss():
    loss = "YetiRank:mode=NDCG;top=10;permutations=2"
    try:
        QuerySoftMaxRanker(
            loss_function=loss, iterations=1, thread_count=4,
            allow_writing_files=False, verbose=False,
        ).fit([[0], [1]], [0, 1], group_id=[1, 1])
    except CatBoostError:
        loss = "YetiRank:permutations=2"
    return loss


def model_name(kind, k):
    return f"{kind}_k{k}"


def fit_models(db, args, k, names):
    started = perf_counter()
    x, y, groups = training_data(
        db, [pool_path(args, hours) for hours in sorted(args.train)], k, names
    )
    report(f"K={k} загрузка {len(y):,} кандидатов ({len(groups):,} в смешанных группах)", started)
    if not (np.any(y == 0) and np.any(y == 1)):
        raise ValueError(f"K={k}: нужны оба класса")
    models = {}
    parameters = dict(depth=6, learning_rate=0.1, random_seed=42, thread_count=4,
                      task_type="CPU", allow_writing_files=False, verbose=False)
    for kind in args.only:
        started = perf_counter()
        if kind == "classifier":
            model = CatBoostClassifier(iterations=140, **parameters).fit(x, y)
        else:
            if not len(groups):
                raise ValueError(f"K={k}: для {kind} нужны запросы с кандидатами обоих классов")
            loss = "QuerySoftMax" if kind == "querysoftmax" else yetirank_loss()
            print(f"K={k} {kind} loss={loss}", flush=True)
            model = QuerySoftMaxRanker(iterations=160, loss_function=loss, **parameters)
            model.fit(x[:len(groups)], y[:len(groups)], group_id=groups)
        name = model_name(kind, k)
        model.set_feature_names(list(names))
        models[name] = (model, len(names))
        if args.save_models is not None:
            args.save_models.mkdir(parents=True, exist_ok=True)
            model.save_model(str(args.save_models / f"{name}.cbm"))
        report(f"K={k} обучена {kind}", started)
    return models


def load_models(args, k):
    models = {}
    names = None
    for kind in args.only:
        name = model_name(kind, k)
        model = CatBoostClassifier().load_model(str(args.load_models / f"{name}.cbm"))
        features = tuple(model.feature_names_)
        if names is not None and names != features:
            raise ValueError(f"K={k}: модели используют разные признаки")
        names = features
        models[name] = (model, len(names))
    return models, names


def evaluate(db, args, k, hours, names, models, writer, metric_names):
    started = perf_counter()
    requests = db.execute(
        "SELECT user_id, request_id, n FROM read_parquet(?) ORDER BY request_id",
        [str(args.data_dir / f"requests_{hours}.parquet")],
    ).fetchnumpy()
    ids = requests["request_id"]
    size = len(ids)
    if not size or np.any(requests["n"] <= 0) or np.any(ids[1:] == ids[:-1]):
        raise ValueError(f"requests_{hours}: ожидаются уникальные положительные запросы")
    totals = np.zeros(len(metric_names))
    columns = feature_sql(names)
    recall_key = f"pool_recall_at_{k}"
    for start in range(0, size, BATCH_SIZE):
        subset = slice(start, start + BATCH_SIZE)
        batch_ids = ids[subset]
        users, n = requests["user_id"][subset], requests["n"][subset]
        rows = db.execute(f"""
            SELECT {columns}, request_id, position AS original_position, target::UTINYINT AS target
            FROM read_parquet(?)
            WHERE position <= ? AND request_id BETWEEN ? AND ?
            ORDER BY request_id, position, item_id
        """, [pool_path(args, hours), k, int(batch_ids[0]), int(batch_ids[-1])]).fetchnumpy()
        result = evaluate_batch(rows, names, models, batch_ids, n)
        if k != 100:
            group = np.searchsorted(batch_ids, rows["request_id"])
            result[recall_key] = np.bincount(group, weights=rows["target"], minlength=len(n)) / n
        metrics = [result[key] for key in metric_names]
        totals += [values.sum() for values in metrics]
        writer.writerows((hours, *record) for record in zip(users, batch_ids, n, *metrics))
    report(f"T={hours} K={k} · {size:,} запросов", started)
    for key, value in zip(metric_names, totals / size):
        print(f"  {key} {value:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Сравнение моделей на расширенных пулах")
    parser.add_argument("--train", nargs="+", type=int)
    parser.add_argument("--test", nargs="+", required=True, type=int)
    parser.add_argument("--prefix", default="wider")
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--k", nargs="+", type=int, choices=KS, default=KS)
    parser.add_argument("--only", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--output", type=Path, default=Path("wider_scores.csv"))
    parser.add_argument("--save-models", type=Path)
    parser.add_argument("--load-models", type=Path)
    args = parser.parse_args()
    if bool(args.train) == bool(args.load_models):
        parser.error("Укажите либо --train, либо --load-models")
    if args.load_models and args.save_models:
        parser.error("--save-models применяется при обучении")
    cutoffs = (args.train or []) + args.test
    if len(set(cutoffs)) != len(cutoffs):
        parser.error("Срезы должны быть уникальными")
    if args.train and max(args.train) + 24 > min(args.test):
        parser.error("Окно меток обучения должно завершиться до первого тестового среза")
    if len(set(args.k)) != len(args.k) or len(set(args.only)) != len(args.only):
        parser.error("--k и --only не должны содержать повторов")

    with duckdb.connect(config={"threads": 4, "memory_limit": "768MB"}) as db:
        for k in args.k:
            if args.train:
                names = numeric_features(db, pool_path(args, min(args.train)))
                models = fit_models(db, args, k, names)
            else:
                models, names = load_models(args, k)
            metric_names = POOL_METRICS + (() if k == 100 else (f"pool_recall_at_{k}",))
            metric_names += tuple(
                f"{name}_{metric}" for name in models for metric in ("ndcg_at_10", "recall_at_100")
            )
            output = args.output
            if len(args.k) > 1:
                output = output.with_name(f"{output.stem}_k{k}{output.suffix}")
            with output.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(("cutoff_hours", "user_id", "request_id", "n", *metric_names))
                for hours in sorted(args.test):
                    evaluate(db, args, k, hours, names, models, writer, metric_names)
            print(output, flush=True)


if __name__ == "__main__":
    main()
