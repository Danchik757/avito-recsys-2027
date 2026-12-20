import argparse
from pathlib import Path
from time import perf_counter

from main import (
    BATCH_SIZE,
    HOUR,
    MODELS,
    candidate_features,
    connect,
    load_catboost,
    prepare_batches,
    prepare_candidates,
    prepare_contacts,
    prepare_fallback,
    prepare_snapshot,
    rank_batch,
    rerank,
    set_batch,
)


def prepare_labels(db, cutoff):
    db.execute("""
        CREATE TEMP TABLE labels AS
        WITH messages AS (
            SELECT DISTINCT user_id, item_id
            FROM history
            WHERE event_type = 'first_text_message'
              AND event_time_offset_us > $1 AND event_time_offset_us <= $2
        )
        SELECT r.request_id, m.item_id
        FROM messages m
        JOIN items i USING (item_id)
        JOIN requests r USING (user_id, microcat_id, region_id)
        ANTI JOIN contacts c ON c.user_id = m.user_id AND c.item_id = m.item_id
        WHERE m.item_id <> r.anchor_item_id
    """, [cutoff, cutoff + 24 * HOUR])
    db.execute("""
        CREATE TEMP TABLE label_counts AS
        SELECT request_id, count(*) AS n FROM labels GROUP BY request_id
    """)
    db.execute("""
        CREATE TEMP VIEW active_requests AS
        SELECT r.* FROM requests r SEMI JOIN label_counts USING (request_id)
    """)


def batch_metrics(db):
    return db.execute("""
        WITH scores AS (
            SELECT a.request_id, count(*) AS size, count(l.item_id) AS hits,
                   sum(CASE WHEN l.item_id IS NOT NULL AND position <= 10
                            THEN 1.0 / log2(position + 1) ELSE 0 END) AS dcg
            FROM ranked a LEFT JOIN labels l USING (request_id, item_id)
            GROUP BY a.request_id
        )
        SELECT coalesce(sum(coalesce(hits, 0) * 1.0 / n), 0),
               coalesce(sum(coalesce(dcg, 0) /
                   list_sum(list_transform(range(1, least(n, 10) + 1), lambda i: 1.0 / log2(i + 1)))), 0),
               count(*) FILTER (WHERE size >= 10),
               count(*) FILTER (WHERE size IS NULL)
        FROM batch b JOIN label_counts USING (request_id) LEFT JOIN scores USING (request_id)
    """).fetchone()


def train_catboost(db, positive, path):
    import numpy as np
    from catboost import CatBoostClassifier

    started = perf_counter()
    features = []
    targets = []
    for start in range(0, positive, BATCH_SIZE):
        set_batch(db, start)
        rank_batch(db, "hybrid", 100)
        x, y = candidate_features(db, with_labels=True)
        features.append(x)
        targets.append(y)
    if not targets:
        raise ValueError("Нет запросов с метками для обучения CatBoost")
    x = np.concatenate(features)
    y = np.concatenate(targets)
    del features, targets
    if np.unique(y).size < 2:
        raise ValueError("Для обучения CatBoost нужны кандидаты обоих классов")
    model = CatBoostClassifier(
        iterations=140, depth=6, learning_rate=0.1, random_seed=42,
        thread_count=4, allow_writing_files=False, verbose=False,
    )
    model.fit(x, y)
    model.save_model(str(path))
    print(f"CatBoost · {len(y):,} кандидатов · {perf_counter() - started:.1f} с", flush=True)


def evaluate(db, model, total, positive, reranker=None):
    started = perf_counter()
    base = [0.0, 0.0, 0, 0]
    reranked = [0.0, 0.0, 0, 0]
    rerank_time = 0.0
    for start in range(0, positive, BATCH_SIZE):
        set_batch(db, start)
        rank_batch(db, model, 100)
        base = [value + increment for value, increment in zip(base, batch_metrics(db))]
        if reranker is not None:
            rerank_start = perf_counter()
            rerank(db, reranker)
            reranked = [value + increment for value, increment in zip(reranked, batch_metrics(db))]
            rerank_time += perf_counter() - rerank_start

    print_metrics(model, base, total, positive, perf_counter() - started - rerank_time)
    if reranker is not None:
        print_metrics("catboost", reranked, total, positive, rerank_time)


def print_metrics(model, totals, total, positive, duration):
    recall, ndcg, full, empty = totals
    print(f"{model} · {duration:.1f} с")
    print(f"  Запросы с метками: Recall@100 {recall / max(1, positive):.6f}, "
          f"NDCG@10 {ndcg / max(1, positive):.6f}")
    print(f"  Все запросы (нулевые оценки без меток): Recall@100 {recall / max(1, total):.6f}, "
          f"NDCG@10 {ndcg / max(1, total):.6f}")
    print(f"  Из {positive:,} запросов с метками: полный top-10 {full:,}, пустые {empty:,}")


def main():
    parser = argparse.ArgumentParser(description="Историческая оценка рекомендаций")
    parser.add_argument("--data-dir", type=Path, default=Path("public_dataset"))
    parser.add_argument("--scratch", type=Path, default=Path(".scratch"))
    parser.add_argument("--cutoff-hours", type=int, choices=(-72, -48, -24), default=-48)
    parser.add_argument("--model", choices=(*MODELS, "both", "all", "catboost"), default="all")
    args = parser.parse_args()
    started = perf_counter()
    cutoff = args.cutoff_hours * HOUR
    model_path = args.scratch / "model.cbm"
    training = args.model == "catboost" and args.cutoff_hours == -72
    reranker = load_catboost(model_path) if args.model == "catboost" and not training else None
    with connect(args.data_dir, args.scratch) as db:
        prepare_snapshot(db, args.data_dir, cutoff)
        total = db.execute("SELECT count(*) FROM requests").fetchone()[0]
        print(f"T = {args.cutoff_hours} ч · построено {total:,} запросов", flush=True)
        prepare_contacts(db, cutoff)
        prepare_labels(db, cutoff)
        positive = prepare_batches(db)
        print(f"С метками {positive:,} запросов", flush=True)
        models = MODELS if args.model == "all" else (args.model,)
        if args.model == "catboost":
            models = ("hybrid",)
        if args.model == "both":
            models = ("baseline", "personal")
        prepare_candidates(db, cutoff, models)
        prepare_fallback(db)
        print(f"Подготовка заняла {perf_counter() - started:.1f} с", flush=True)
        if training:
            train_catboost(db, positive, model_path)
        else:
            for model in models:
                evaluate(db, model, total, positive, reranker)


if __name__ == "__main__":
    main()
