import argparse
from pathlib import Path
from time import perf_counter

from main import (
    BATCH_SIZE,
    HOUR,
    MODELS,
    connect,
    prepare_batches,
    prepare_candidates,
    prepare_contacts,
    prepare_fallback,
    prepare_snapshot,
    rank_batch,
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


def evaluate(db, model, total, positive):
    started = perf_counter()
    recall = ndcg = full = empty = 0
    for start in range(0, positive, BATCH_SIZE):
        set_batch(db, start)
        rank_batch(db, model, 100)
        batch_recall, batch_ndcg, batch_full, batch_empty = batch_metrics(db)
        recall += batch_recall
        ndcg += batch_ndcg
        full += batch_full
        empty += batch_empty

    print(f"{model} · {perf_counter() - started:.1f} с")
    print(f"  Запросы с метками: Recall@100 {recall / max(1, positive):.6f}, "
          f"NDCG@10 {ndcg / max(1, positive):.6f}")
    print(f"  Все запросы (нулевые оценки без меток): Recall@100 {recall / max(1, total):.6f}, "
          f"NDCG@10 {ndcg / max(1, total):.6f}")
    print(f"  Из {positive:,} запросов с метками: полный top-10 {full:,}, пустые {empty:,}")


def main():
    parser = argparse.ArgumentParser(description="Историческая оценка рекомендаций")
    parser.add_argument("--data-dir", type=Path, default=Path("public_dataset"))
    parser.add_argument("--scratch", type=Path, default=Path(".scratch"))
    parser.add_argument("--cutoff-hours", type=int, choices=(-48, -24), default=-48)
    parser.add_argument("--model", choices=(*MODELS, "both", "all"), default="all")
    args = parser.parse_args()
    started = perf_counter()
    cutoff = args.cutoff_hours * HOUR
    with connect(args.data_dir, args.scratch) as db:
        prepare_snapshot(db, args.data_dir, cutoff)
        total = db.execute("SELECT count(*) FROM requests").fetchone()[0]
        print(f"T = {args.cutoff_hours} ч · построено {total:,} запросов", flush=True)
        prepare_contacts(db, cutoff)
        prepare_labels(db, cutoff)
        positive = prepare_batches(db)
        print(f"С метками {positive:,} запросов", flush=True)
        models = MODELS if args.model == "all" else (args.model,)
        if args.model == "both":
            models = ("baseline", "personal")
        prepare_candidates(db, cutoff, models)
        prepare_fallback(db)
        print(f"Подготовка заняла {perf_counter() - started:.1f} с", flush=True)
        for model in models:
            evaluate(db, model, total, positive)


if __name__ == "__main__":
    main()
