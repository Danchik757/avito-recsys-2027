import argparse
import csv
from pathlib import Path
from time import perf_counter

import duckdb


HOUR = 3_600_000_000
POPULAR_LIMIT = 150
PERSONAL_LIMIT = 80
BATCH_SIZE = 10_000
MODELS = ("baseline", "personal", "long", "hybrid")
FEATURES = (
    "popular_rank", "personal_rank", "neighbor_rank", "personal_views",
    "personal_favorite", "age_hours", "messages", "favorites", "views",
    "pair_weight", "destination_views", "position",
)


def connect(data_dir, scratch):
    scratch.mkdir(parents=True, exist_ok=True)
    db = duckdb.connect()
    db.execute("SET threads = 4")
    db.execute("SET memory_limit = '4GB'")
    db.execute("SET max_temp_directory_size = '2GB'")
    db.execute("SET temp_directory = ?", [str(scratch.resolve())])
    db.read_parquet(str(data_dir / "history.parquet")).create_view("history")
    db.read_parquet(str(data_dir / "catalog.parquet")).create_view("catalog")
    return db


def prepare_snapshot(db, data_dir, cutoff):
    if cutoff == 0:
        db.execute("CREATE TEMP VIEW items AS SELECT item_id, microcat_id, region_id FROM catalog")
        db.read_parquet(str(data_dir / "requests_extra.parquet")).create_view("test_requests")
        db.execute("""
            CREATE TEMP TABLE requests AS
            SELECT r.request_id, r.user_id, r.anchor_item_id, i.microcat_id, i.region_id
            FROM test_requests r
            LEFT JOIN items i ON i.item_id = r.anchor_item_id
        """)
        return

    db.execute("""
        CREATE TEMP TABLE items AS
        SELECT item_id, meta.mc AS microcat_id, meta.rg AS region_id
        FROM (
            SELECT item_id,
                   arg_max(struct_pack(mc := microcat_id, rg := region_id),
                           struct_pack(t := event_time_offset_us,
                                       mc := microcat_id, rg := region_id)) AS meta
            FROM history
            WHERE event_time_offset_us <= $1
            GROUP BY item_id
        )
    """, [cutoff])
    db.execute("""
        CREATE TEMP TABLE requests AS
        WITH anchors AS (
            SELECT user_id, microcat_id, region_id,
                   arg_max(item_id, struct_pack(t := event_time_offset_us,
                                                i := -CAST(item_id AS HUGEINT))) AS anchor_item_id
            FROM history
            WHERE event_time_offset_us BETWEEN $1 AND $2
              AND event_type = 'view' AND region_id IS NOT NULL AND microcat_id IS NOT NULL
            GROUP BY user_id, microcat_id, region_id
        )
        SELECT row_number() OVER (ORDER BY user_id, microcat_id, region_id) AS request_id, *
        FROM anchors
    """, [cutoff - 6 * HOUR, cutoff])


def prepare_contacts(db, cutoff):
    db.execute("""
        CREATE TEMP TABLE contacts AS
        SELECT DISTINCT h.user_id, h.item_id
        FROM history h SEMI JOIN (SELECT DISTINCT user_id FROM requests) r USING (user_id)
        WHERE event_type = 'first_text_message' AND event_time_offset_us <= $1
    """, [cutoff])


def prepare_candidates(db, cutoff, models):
    started = perf_counter()
    db.execute("""
        CREATE TEMP TABLE request_groups AS
        SELECT DISTINCT microcat_id, region_id FROM active_requests
        WHERE microcat_id IS NOT NULL AND region_id IS NOT NULL
    """)
    db.execute("""
        CREATE TEMP TABLE popular AS
        WITH visitors AS (
            SELECT item_id, user_id, max(
                CASE event_type WHEN 'first_text_message' THEN 3 WHEN 'favorite' THEN 2 ELSE 1 END
            ) AS signal
            FROM history
            WHERE event_time_offset_us > $1 AND event_time_offset_us <= $2
            GROUP BY item_id, user_id
        ), counts AS (
            SELECT item_id, count(*) FILTER (WHERE signal = 3) AS messages,
                   count(*) FILTER (WHERE signal = 2) AS favorites,
                   count(*) FILTER (WHERE signal = 1) AS views
            FROM visitors GROUP BY item_id
        )
        SELECT microcat_id, region_id, item_id, messages, favorites, views,
               row_number() OVER (PARTITION BY microcat_id, region_id
                                  ORDER BY messages DESC, favorites DESC, views DESC, item_id) AS rank
        FROM counts JOIN items USING (item_id)
        JOIN request_groups USING (microcat_id, region_id)
        QUALIFY rank <= $3
    """, [cutoff - 72 * HOUR, cutoff, POPULAR_LIMIT])
    print(f"Популярность по группам · {perf_counter() - started:.1f} с", flush=True)
    if "personal" in models:
        prepare_personal(db, cutoff)
    if "long" in models or "hybrid" in models:
        prepare_long(db, cutoff)
    if "hybrid" in models:
        prepare_neighbors(db, cutoff)


def prepare_personal(db, cutoff):
    started = perf_counter()
    db.execute("""
        CREATE TEMP TABLE personal_items AS
        WITH user_items AS (
            SELECT h.user_id, h.item_id, max(event_time_offset_us) AS latest,
                   max(event_time_offset_us) FILTER (WHERE event_type = 'favorite') AS favorite
            FROM history h
            SEMI JOIN (SELECT DISTINCT user_id FROM active_requests) r USING (user_id)
            WHERE event_time_offset_us > $1 AND event_time_offset_us <= $2
              AND event_type IN ('view', 'favorite')
            GROUP BY h.user_id, h.item_id
        )
        SELECT user_id, microcat_id, region_id, item_id,
               row_number() OVER (PARTITION BY user_id, microcat_id, region_id
                                  ORDER BY favorite DESC NULLS LAST, latest DESC, item_id) AS rank
        FROM user_items JOIN items USING (item_id)
        JOIN request_groups USING (microcat_id, region_id)
        ANTI JOIN contacts USING (user_id, item_id)
        QUALIFY rank <= $3
    """, [cutoff - 72 * HOUR, cutoff, PERSONAL_LIMIT])


    print(f"Личная история за 72 ч · {perf_counter() - started:.1f} с", flush=True)


def prepare_long(db, cutoff):
    started = perf_counter()
    db.execute("""
        CREATE TEMP TABLE long_items AS
        WITH user_items AS (
            SELECT h.user_id, h.item_id, max(event_time_offset_us) AS latest,
                   count(*) FILTER (WHERE event_type = 'view') AS views,
                   bool_or(event_type = 'favorite') AS favorite
            FROM history h
            SEMI JOIN (SELECT DISTINCT user_id FROM active_requests) r USING (user_id)
            WHERE event_time_offset_us > $1 AND event_time_offset_us <= $2
              AND event_type IN ('view', 'favorite')
            GROUP BY h.user_id, h.item_id
        ), scored AS (
            SELECT user_id, microcat_id, region_id, item_id, latest, views, favorite,
                   ($2 - latest) / $5 AS age_hours,
                   (1 + 1.5 * favorite::INT + 0.6 * ln(views + 1))
                       / pow(1 + ($2 - latest) / $3, 0.65) AS score
            FROM user_items JOIN items USING (item_id)
            SEMI JOIN (SELECT DISTINCT user_id, microcat_id, region_id FROM active_requests) r
                USING (user_id, microcat_id, region_id)
            ANTI JOIN contacts USING (user_id, item_id)
        )
        SELECT user_id, microcat_id, region_id, item_id, views, favorite, age_hours,
               row_number() OVER (PARTITION BY user_id, microcat_id, region_id
                                  ORDER BY score DESC, latest DESC, item_id) AS rank
        FROM scored
        QUALIFY rank <= $4
    """, [cutoff - 21 * 24 * HOUR, cutoff, 24 * HOUR, PERSONAL_LIMIT, HOUR])
    print(f"Личная история за 21 день · {perf_counter() - started:.1f} с", flush=True)


def prepare_neighbors(db, cutoff):
    started = perf_counter()
    start = cutoff - 7 * 24 * HOUR
    db.execute("""
        CREATE TEMP TABLE anchors AS
        SELECT DISTINCT anchor_item_id, microcat_id, region_id FROM active_requests
        WHERE microcat_id IS NOT NULL AND region_id IS NOT NULL
    """)
    db.execute("""
        CREATE TEMP TABLE pair_weights AS
        SELECT a.anchor_item_id, a.microcat_id, a.region_id, i.item_id, 0::HUGEINT AS weight
        FROM anchors a CROSS JOIN items i WHERE false
    """)
    partitions = 8
    for part in range(partitions):
        db.execute("""
            INSERT INTO pair_weights
            WITH sequence AS (
                SELECT h.user_id, h.microcat_id, h.region_id, h.item_id, h.event_type,
                       h.event_time_offset_us,
                       list(struct_pack(id := h.item_id, t := h.event_time_offset_us,
                             w := CASE h.event_type WHEN 'first_text_message' THEN 8
                                                   WHEN 'favorite' THEN 3 ELSE 1 END))
                           OVER (PARTITION BY h.user_id, h.microcat_id, h.region_id
                                 ORDER BY h.event_time_offset_us, h.item_id, h.event_type
                                 ROWS BETWEEN 1 FOLLOWING AND 3 FOLLOWING) AS next_events
                FROM history h SEMI JOIN request_groups USING (microcat_id, region_id)
                WHERE h.event_time_offset_us > $1 AND h.event_time_offset_us <= $2
                  AND hash(h.user_id) % $3 = $4
            ), transitions AS (
                SELECT s.user_id, a.anchor_item_id, s.microcat_id, s.region_id,
                       s.event_time_offset_us, unnest(s.next_events) AS dst
                FROM sequence s
                JOIN anchors a ON a.anchor_item_id = s.item_id
                              AND a.microcat_id = s.microcat_id AND a.region_id = s.region_id
                WHERE s.event_type = 'view'
            ), contributions AS (
                SELECT user_id, anchor_item_id, t.microcat_id, t.region_id, i.item_id,
                       max(dst.w) AS weight
                FROM transitions t JOIN items i
                  ON i.item_id = t.dst.id AND i.microcat_id = t.microcat_id AND i.region_id = t.region_id
                WHERE dst.id <> anchor_item_id AND dst.t <= event_time_offset_us + $5
                GROUP BY user_id, anchor_item_id, t.microcat_id, t.region_id, i.item_id
            )
            SELECT anchor_item_id, microcat_id, region_id, item_id, sum(weight)
            FROM contributions GROUP BY anchor_item_id, microcat_id, region_id, item_id
        """, [start, cutoff, partitions, part, 24 * HOUR])
    db.execute("""
        CREATE TEMP TABLE neighbors AS
        WITH view_counts AS (
            SELECT h.item_id, count(*) AS views
            FROM history h SEMI JOIN (SELECT DISTINCT item_id FROM pair_weights) p USING (item_id)
            WHERE event_time_offset_us > $1 AND event_time_offset_us <= $2 AND event_type = 'view'
            GROUP BY h.item_id
        ), pairs AS (
            SELECT anchor_item_id, microcat_id, region_id, item_id, sum(weight) AS weight
            FROM pair_weights GROUP BY anchor_item_id, microcat_id, region_id, item_id
        )
        SELECT anchor_item_id, microcat_id, region_id, item_id, weight, coalesce(views, 0) AS views,
               row_number() OVER (PARTITION BY anchor_item_id, microcat_id, region_id
                                  ORDER BY weight / pow(5 + coalesce(views, 0), 0.35) DESC,
                                           item_id) AS rank
        FROM pairs LEFT JOIN view_counts USING (item_id)
        QUALIFY rank <= 60
    """, [start, cutoff])
    db.execute("DROP TABLE pair_weights")
    print(f"Переходы между объявлениями · {perf_counter() - started:.1f} с", flush=True)


def prepare_fallback(db):
    # Номер в группе позволяет добирать каталог порциями только для коротких выдач.
    db.execute("""
        CREATE TEMP TABLE fallback AS
        SELECT i.microcat_id, i.region_id, i.item_id,
               row_number() OVER (PARTITION BY i.microcat_id, i.region_id ORDER BY i.item_id) AS slot
        FROM items i SEMI JOIN request_groups g USING (microcat_id, region_id)
        ORDER BY slot
    """)


def rank_batch(db, model, limit):
    personal_sql = ""
    if model == "personal":
        personal_sql = """
            UNION ALL
            SELECT b.request_id, p.item_id, 1.0 / (60 + p.rank) AS score
            FROM batch b JOIN personal_items p USING (user_id, microcat_id, region_id)
            WHERE p.item_id <> b.anchor_item_id
        """
    if model in ("long", "hybrid"):
        personal_sql = """
            UNION ALL BY NAME
            SELECT b.request_id, p.item_id, round(3e8 / (60 + p.rank))::BIGINT AS score,
                   p.rank AS personal_rank, p.views AS personal_views,
                   p.favorite::INT AS personal_favorite, p.age_hours
            FROM batch b JOIN long_items p USING (user_id, microcat_id, region_id)
            WHERE p.item_id <> b.anchor_item_id
        """
    neighbors_sql = """
        UNION ALL BY NAME
        SELECT b.request_id, p.item_id, round(1.4e8 / (60 + p.rank))::BIGINT AS score,
               p.rank AS neighbor_rank, p.weight AS pair_weight, p.views AS destination_views
        FROM batch b JOIN neighbors p USING (anchor_item_id, microcat_id, region_id)
        ANTI JOIN contacts c ON c.user_id = b.user_id AND c.item_id = p.item_id
        WHERE p.item_id <> b.anchor_item_id
    """ if model == "hybrid" else ""
    popular_score = "1.0 / (60 + p.rank)"
    if model in ("long", "hybrid"):
        popular_score = "round(1e8 / (60 + p.rank))::BIGINT"
    popular_features = ""
    feature_aggregates = ""
    if model == "hybrid":
        popular_features = ", p.rank AS popular_rank, p.messages, p.favorites, p.views"
        feature_aggregates = "".join(f", max({name}) AS {name}" for name in FEATURES[:-1])
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE ranked AS
        WITH candidates AS (
            SELECT b.request_id, p.item_id, {popular_score} AS score {popular_features}
            FROM batch b JOIN popular p USING (microcat_id, region_id)
            ANTI JOIN contacts c ON c.user_id = b.user_id AND c.item_id = p.item_id
            WHERE p.item_id <> b.anchor_item_id
            {personal_sql}
            {neighbors_sql}
        )
        SELECT request_id, item_id,
               row_number() OVER (PARTITION BY request_id ORDER BY sum(score) DESC, item_id) AS position
               {feature_aggregates}
        FROM candidates GROUP BY request_id, item_id
        QUALIFY position <= $1
    """, [limit])
    db.execute("""
        CREATE OR REPLACE TEMP TABLE short AS
        SELECT b.*, coalesce(a.n, 0) AS n
        FROM batch b LEFT JOIN (SELECT request_id, count(*) AS n FROM ranked GROUP BY request_id) a
        USING (request_id)
        WHERE coalesce(a.n, 0) < $1 AND b.microcat_id IS NOT NULL AND b.region_id IS NOT NULL
    """, [limit])

    slot = 0
    while db.execute("SELECT EXISTS (FROM short)").fetchone()[0]:
        db.execute("""
            CREATE OR REPLACE TEMP TABLE page AS
            SELECT f.* FROM fallback f
            SEMI JOIN short s USING (microcat_id, region_id)
            WHERE f.slot > $1 AND f.slot <= $2
        """, [slot, slot + POPULAR_LIMIT])
        if not db.execute("SELECT EXISTS (FROM page)").fetchone()[0]:
            break
        db.execute("""
            INSERT INTO ranked (request_id, item_id, position)
            SELECT b.request_id, f.item_id,
                   b.n + row_number() OVER (PARTITION BY b.request_id ORDER BY f.slot) AS position
            FROM short b JOIN page f USING (microcat_id, region_id)
            ANTI JOIN contacts c ON c.user_id = b.user_id AND c.item_id = f.item_id
            ANTI JOIN ranked a ON a.request_id = b.request_id AND a.item_id = f.item_id
            WHERE f.item_id <> b.anchor_item_id
            QUALIFY position <= $1
        """, [limit])
        db.execute("""
            CREATE OR REPLACE TEMP TABLE short AS
            SELECT b.request_id, b.user_id, b.anchor_item_id, b.microcat_id, b.region_id,
                   coalesce(a.n, 0) AS n
            FROM short b LEFT JOIN (
                SELECT request_id, count(*) AS n FROM ranked SEMI JOIN short USING (request_id)
                GROUP BY request_id
            ) a USING (request_id)
            WHERE coalesce(a.n, 0) < $1
              AND EXISTS (
                  SELECT 1 FROM page f
                  WHERE f.microcat_id = b.microcat_id AND f.region_id = b.region_id AND f.slot = $2
              )
        """, [limit, slot + POPULAR_LIMIT])
        slot += POPULAR_LIMIT


def candidate_features(db, with_labels=False):
    import numpy as np

    # Порядок строк используется и при записи предсказаний обратно в DuckDB.
    features_sql = ", ".join(f"a.{name}::FLOAT AS {name}" for name in FEATURES)
    targets_sql = ", (l.item_id IS NOT NULL)::UTINYINT AS target" if with_labels else ""
    join_sql = "LEFT JOIN labels l USING (request_id, item_id)" if with_labels else ""
    data = db.execute(f"""
        SELECT {features_sql}{targets_sql}
        FROM ranked a {join_sql}
        ORDER BY a.request_id, a.position
    """).fetchnumpy()
    features = np.column_stack([np.ma.filled(data[name], np.nan) for name in FEATURES])
    return features, data.get("target")


def load_catboost(path):
    from catboost import CatBoostClassifier

    model = CatBoostClassifier()
    model.load_model(str(path))
    return model


def rerank(db, model):
    features, _ = candidate_features(db)
    if not len(features):
        return
    scores = model.predict(features, prediction_type="RawFormulaVal", thread_count=4)
    db.execute("""
        CREATE OR REPLACE TEMP TABLE ranked AS
        WITH candidates AS (
            SELECT request_id, item_id, position,
                   row_number() OVER (ORDER BY request_id, position) AS row_id
            FROM ranked
        ), predictions AS (
            SELECT score, row_id FROM unnest($1::DOUBLE[]) WITH ORDINALITY AS p(score, row_id)
        )
        SELECT request_id, item_id,
               row_number() OVER (PARTITION BY request_id ORDER BY score DESC, position) AS position
        FROM candidates JOIN predictions USING (row_id)
    """, [scores.tolist()])


def prepare_batches(db):
    db.execute("""
        CREATE TEMP TABLE ordered_requests AS
        SELECT *, row_number() OVER (ORDER BY request_id) AS row_id FROM active_requests
        ORDER BY row_id
    """)
    return db.execute("SELECT count(*) FROM ordered_requests").fetchone()[0]


def set_batch(db, start):
    db.execute("""
        CREATE OR REPLACE TEMP TABLE batch AS
        SELECT request_id, user_id, anchor_item_id, microcat_id, region_id
        FROM ordered_requests WHERE row_id > $1 AND row_id <= $2
    """, [start, start + BATCH_SIZE])


def export(db, data_dir, output_dir, model, reranker=None):
    start_time = perf_counter()
    prepare_snapshot(db, data_dir, 0)
    prepare_contacts(db, 0)
    db.execute("CREATE TEMP VIEW active_requests AS SELECT * FROM requests")
    prepare_candidates(db, 0, (model,))
    prepare_fallback(db)
    total = prepare_batches(db)
    small_ids = {
        row[0] for row in db.execute(
            "SELECT request_id FROM read_parquet(?)", [str(data_dir / "requests.parquet")]
        ).fetchall()
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    small_path = output_dir / "answer.csv"
    large_path = output_dir / "answer_extra.csv"
    small_count = 0
    with small_path.open("w", encoding="utf-8", newline="") as small_file, large_path.open(
        "w", encoding="utf-8", newline=""
    ) as large_file:
        small = csv.writer(small_file, lineterminator="\n")
        large = csv.writer(large_file, lineterminator="\n")
        for writer in (small, large):
            writer.writerow(("request_id", "item_ids"))
        for start in range(0, total, BATCH_SIZE):
            set_batch(db, start)
            rank_batch(db, model, 100 if reranker else 10)
            if reranker:
                rerank(db, reranker)
            rows = db.execute("""
                SELECT b.request_id, coalesce(string_agg(a.item_id::VARCHAR, ' ' ORDER BY a.position), '')
                FROM batch b LEFT JOIN ranked a USING (request_id)
                WHERE a.position <= 10 OR a.position IS NULL
                GROUP BY b.request_id ORDER BY b.request_id
            """).fetchall()
            large.writerows(rows)
            for request_id, item_ids in rows:
                if request_id in small_ids:
                    small.writerow((request_id, item_ids))
                    small_count += 1
            print(f"Экспорт {start + len(rows):,}/{total:,}", flush=True)
    if small_count != len(small_ids) or small_path.stat().st_size > 5_000_000:
        raise ValueError("answer.csv не соответствует числу запросов или лимиту размера")
    print(f"Экспорт занял {perf_counter() - start_time:.1f} с")


def main():
    parser = argparse.ArgumentParser(description="Рекомендации объявлений")
    parser.add_argument("--data-dir", type=Path, default=Path("public_dataset"))
    parser.add_argument("--scratch", type=Path, default=Path(".scratch"))
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--model", choices=(*MODELS, "catboost"), default="personal")
    args = parser.parse_args()
    reranker = load_catboost(args.scratch / "model.cbm") if args.model == "catboost" else None
    with connect(args.data_dir, args.scratch) as db:
        export(db, args.data_dir, args.output_dir, "hybrid" if reranker else args.model, reranker)


if __name__ == "__main__":
    main()
