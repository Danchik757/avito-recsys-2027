import argparse
from pathlib import Path
from time import perf_counter

from main import (
    BATCH_SIZE,
    HOUR,
    MODELS,
    candidate_features,
    catboost_path,
    connect,
    load_catboost,
    prepare_batches,
    prepare_candidates,
    prepare_contacts,
    prepare_fallback,
    prepare_item_context,
    prepare_snapshot,
    rank_batch,
    rerank,
    set_batch,
)


def prepare_labels(db, cutoff):
    # Признаки используют события до T включительно, метки берутся из (T, T + 24 ч].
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
    # Ранжируем только запросы с метками, остальные дают ноль при общем усреднении.
    db.execute("""
        CREATE TEMP VIEW active_requests AS
        SELECT r.* FROM requests r SEMI JOIN label_counts USING (request_id)
    """)


SEGMENTS = (
    "Без соседей", "С соседями", "Группа ≤1000", "Группа >1000",
)


def prepare_segments(db):
    db.execute("""
        CREATE TEMP TABLE request_segments AS
        WITH group_sizes AS (
            SELECT microcat_id, region_id, max(slot) AS n
            FROM fallback GROUP BY microcat_id, region_id
        ), anchors_with_neighbors AS (
            SELECT DISTINCT anchor_item_id, microcat_id, region_id FROM neighbors
        )
        SELECT r.request_id,
               CASE WHEN a.anchor_item_id IS NULL THEN 'Без соседей' ELSE 'С соседями' END AS neighbors,
               CASE WHEN coalesce(g.n, 0) <= 1000 THEN 'Группа ≤1000' ELSE 'Группа >1000' END AS catalog
        FROM active_requests r
        LEFT JOIN group_sizes g USING (microcat_id, region_id)
        LEFT JOIN anchors_with_neighbors a USING (anchor_item_id, microcat_id, region_id)
    """)


def batch_metrics(db, segments=False):
    segment_sql = """
        JOIN request_segments USING (request_id)
        CROSS JOIN LATERAL (VALUES ('Все'), (neighbors), (catalog)) AS s(segment)
    """ if segments else "CROSS JOIN (VALUES ('Все')) AS s(segment)"
    return db.execute(f"""
        WITH scores AS (
            SELECT a.request_id, count(*) AS size, count(l.item_id) AS hits,
                   sum(CASE WHEN l.item_id IS NOT NULL AND position <= 10
                            THEN 1.0 / log2(position + 1) ELSE 0 END) AS dcg
            FROM ranked a LEFT JOIN labels l USING (request_id, item_id)
            GROUP BY a.request_id
        ), per_request AS (
            SELECT b.request_id, coalesce(hits, 0) * 1.0 / n AS recall,
                   coalesce(dcg, 0) / list_sum(list_transform(
                       range(1, least(n, 10) + 1), lambda i: 1.0 / log2(i + 1)
                   )) AS ndcg,
                   size
            FROM batch b JOIN label_counts USING (request_id) LEFT JOIN scores USING (request_id)
        )
        SELECT segment, sum(recall), sum(ndcg),
               count(*) FILTER (WHERE size >= 10), count(*) FILTER (WHERE size IS NULL), count(*)
        FROM per_request {segment_sql}
        GROUP BY segment
    """).fetchall()


def accumulate_metrics(totals, rows):
    for segment, *metrics in rows:
        previous = totals.get(segment, (0.0, 0.0, 0, 0, 0))
        totals[segment] = tuple(value + increment for value, increment in zip(previous, metrics))


def train_catboost(db, positive, path, extended=False):
    import numpy as np
    from catboost import CatBoostClassifier

    started = perf_counter()
    features = []
    targets = []
    for start in range(0, positive, BATCH_SIZE):
        set_batch(db, start)
        rank_batch(db, "hybrid", 100, extended=extended)
        x, y = candidate_features(db, with_labels=True, extended=extended)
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


def evaluate(db, model, total, positive, reranker=None, extended=False, segments=False):
    started = perf_counter()
    base = {}
    reranked = {}
    rerank_time = 0.0
    for start in range(0, positive, BATCH_SIZE):
        set_batch(db, start)
        rank_batch(db, model, 100, extended=extended)
        accumulate_metrics(base, batch_metrics(db, segments))
        if reranker is not None:
            rerank_start = perf_counter()
            rerank(db, reranker, extended=extended)
            accumulate_metrics(reranked, batch_metrics(db, segments))
            rerank_time += perf_counter() - rerank_start

    print_metrics(model, base, total, positive, perf_counter() - started - rerank_time, segments)
    if reranker is not None:
        print_metrics("catboost", reranked, total, positive, rerank_time, segments)


def print_metrics(model, totals, total, positive, duration, segments):
    recall, ndcg, full, empty, _ = totals.get("Все", (0.0, 0.0, 0, 0, 0))
    print(f"{model} · {duration:.1f} с")
    print(f"  Запросы с метками: Recall@100 {recall / max(1, positive):.6f}, "
          f"NDCG@10 {ndcg / max(1, positive):.6f}")
    print(f"  Все запросы (нулевые оценки без меток): Recall@100 {recall / max(1, total):.6f}, "
          f"NDCG@10 {ndcg / max(1, total):.6f}")
    print(f"  Из {positive:,} запросов с метками: полный top-10 {full:,}, пустые {empty:,}")


    if segments:
        for segment in SEGMENTS:
            recall, ndcg, _, _, n = totals.get(segment, (0.0, 0.0, 0, 0, 0))
            metrics = f"NDCG@10 {ndcg / n:.6f}, Recall@100 {recall / n:.6f}" if n else "NDCG@10 —, Recall@100 —"
            print(f"  {segment} · N={n:,} с метками · {metrics}")


def main():
    parser = argparse.ArgumentParser(description="Историческая оценка рекомендаций")
    parser.add_argument("--data-dir", type=Path, default=Path("public_dataset"))
    parser.add_argument("--scratch", type=Path, default=Path(".scratch"))
    parser.add_argument("--cutoff-hours", type=int, choices=(-72, -48, -24), default=-48)
    parser.add_argument("--model", choices=(*MODELS, "all", "catboost", "covisit"), default="all")
    parser.add_argument("--basic-features", action="store_true")
    parser.add_argument("--segments", action="store_true")
    args = parser.parse_args()
    started = perf_counter()
    cutoff = args.cutoff_hours * HOUR
    model_path = catboost_path(args.scratch, args.basic_features)
    extended = args.model == "catboost" and not args.basic_features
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
        if args.model == "covisit":
            models = ("hybrid", "covisit")
        prepare_candidates(db, cutoff, models)
        prepare_fallback(db)
        if extended:
            prepare_item_context(db, cutoff)
        segments = args.segments and not training and "hybrid" in models
        if segments:
            prepare_segments(db)
        print(f"Подготовка заняла {perf_counter() - started:.1f} с", flush=True)
        if training:
            train_catboost(db, positive, model_path, extended=extended)
        else:
            for model in models:
                evaluate(
                    db, model, total, positive, reranker, extended=extended,
                    segments=segments and model == "hybrid",
                )


if __name__ == "__main__":
    main()
