import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from collect import write_parquet
from main import CONTEXT_FEATURES, FEATURES, HOUR, connect


EXTRA = ("old_rank", "graph_rank", "graph_score", "graph_users", "graph_seeds", "rrf_score")


def retrieve(db, cutoff):
    db.execute("""
        CREATE TEMP TABLE seeds AS
        WITH last_views AS (
            SELECT r.request_id, h.item_id, max(h.event_time_offset_us) AS seen_at
            FROM history h
            JOIN requests r USING (user_id, microcat_id, region_id)
            WHERE h.event_type = 'view' AND h.event_time_offset_us BETWEEN $1 AND $2
            GROUP BY r.request_id, h.item_id
        ), seed_times AS (
            SELECT * FROM last_views UNION ALL
            SELECT request_id, anchor_item_id, $2 FROM requests
        )
        SELECT r.request_id, r.user_id, r.microcat_id, r.region_id, s.item_id AS seed_id,
               exp((max(s.seen_at) - $2) / $3) AS seed_weight
        FROM seed_times s JOIN requests r USING (request_id)
        WHERE s.item_id IS NOT NULL AND r.microcat_id IS NOT NULL AND r.region_id IS NOT NULL
        GROUP BY r.request_id, r.user_id, r.microcat_id, r.region_id, r.anchor_item_id, s.item_id
        QUALIFY row_number() OVER (PARTITION BY r.request_id ORDER BY
            (s.item_id = r.anchor_item_id) DESC, max(s.seen_at) DESC, s.item_id) <= 4
    """, [cutoff - 72 * HOUR, cutoff, 72 * HOUR])
    db.execute("""
        CREATE TEMP TABLE seed_items AS SELECT DISTINCT seed_id, microcat_id, region_id FROM seeds;
        CREATE TEMP TABLE graph_groups AS SELECT DISTINCT microcat_id, region_id FROM seed_items;
        CREATE TEMP TABLE contributions AS
        SELECT user_id, item_id AS seed_id, microcat_id, region_id, item_id, 0::DECIMAL(18, 12) AS weight
        FROM history WHERE false
    """)
    # Разбиваем по пользователям, сохраняя последовательность просмотров каждого целиком.
    for part in range(8):
        db.execute("""
            INSERT INTO contributions
            WITH sequence AS (
                SELECT h.user_id, h.item_id, h.microcat_id, h.region_id, h.event_time_offset_us,
                       list(struct_pack(id := h.item_id, t := h.event_time_offset_us))
                           OVER (w ROWS BETWEEN 5 PRECEDING AND 5 FOLLOWING) AS neighbors
                FROM history h SEMI JOIN graph_groups USING (microcat_id, region_id)
                WHERE h.event_type = 'view' AND h.event_time_offset_us BETWEEN $1 AND $2
                  AND hash(h.user_id) % 8 = $3
                WINDOW w AS (PARTITION BY h.user_id, h.microcat_id, h.region_id
                             ORDER BY h.event_time_offset_us, h.item_id)
            ), pairs AS (
                SELECT s.user_id, s.item_id AS seed_id, s.microcat_id, s.region_id,
                       s.event_time_offset_us, unnest(s.neighbors) AS dst
                FROM sequence s SEMI JOIN seed_items a
                  ON a.seed_id = s.item_id AND a.microcat_id = s.microcat_id AND a.region_id = s.region_id
            )
            SELECT user_id, seed_id, microcat_id, region_id, dst.id AS item_id,
                   max(exp((greatest(dst.t, event_time_offset_us) - $2) / $5)) AS weight
            FROM pairs
            WHERE dst.id <> seed_id AND abs(dst.t - event_time_offset_us) <= $4
            GROUP BY ALL
        """, [cutoff - 168 * HOUR, cutoff, part, 3 * HOUR, 168 * HOUR])

    if cutoff == 0:
        db.execute("""
            CREATE TEMP VIEW items AS SELECT item_id, microcat_id, region_id, location_id
            FROM catalog SEMI JOIN contributions USING (item_id)
        """)
    else:
        db.execute("""
            CREATE TEMP TABLE items AS
            WITH metadata AS (
                SELECT item_id, arg_max(struct_pack(mc := microcat_id, rg := region_id, loc := location_id),
                                struct_pack(t := event_time_offset_us, mc := microcat_id,
                                            rg := region_id, loc := location_id)) AS meta
                FROM history SEMI JOIN contributions USING (item_id)
                WHERE event_time_offset_us <= $1 GROUP BY item_id
            )
            SELECT item_id, meta.mc AS microcat_id, meta.rg AS region_id, meta.loc AS location_id
            FROM metadata
        """, [cutoff])
    db.execute("""
        CREATE TEMP TABLE edges AS
        SELECT seed_id, microcat_id, region_id, item_id, count(*) AS users, sum(weight) AS weight
        FROM contributions SEMI JOIN items USING (item_id, microcat_id, region_id)
        GROUP BY seed_id, microcat_id, region_id, item_id
    """)
    db.execute("""
        CREATE TEMP TABLE graph_top AS
        WITH frequency AS (
            SELECT item_id, count(*) AS views FROM history SEMI JOIN items USING (item_id)
            WHERE event_type = 'view' AND event_time_offset_us BETWEEN $1 AND $2 GROUP BY item_id
        ), scores AS (
            SELECT s.request_id, e.item_id, count(*) AS graph_seeds,
                   round(sum((s.seed_weight * (e.weight - coalesce(own.weight, 0)))::DECIMAL(30, 12))
                         / pow(5 + coalesce(max(f.views), 0), 0.35), 10) AS graph_score
            FROM seeds s JOIN edges e USING (seed_id, microcat_id, region_id)
            JOIN requests r USING (request_id)
            ANTI JOIN contacts c ON c.user_id = s.user_id AND c.item_id = e.item_id
            LEFT JOIN contributions own ON own.user_id = s.user_id AND own.seed_id = s.seed_id
                 AND own.microcat_id = s.microcat_id AND own.region_id = s.region_id AND own.item_id = e.item_id
            LEFT JOIN frequency f ON f.item_id = e.item_id
            WHERE e.item_id <> r.anchor_item_id AND e.users > (own.weight IS NOT NULL)::INT
            GROUP BY s.request_id, e.item_id
        )
        SELECT *, row_number() OVER (
            PARTITION BY request_id ORDER BY graph_score DESC, graph_seeds DESC, item_id
        ) AS graph_rank FROM scores QUALIFY graph_rank <= 50
    """, [cutoff - 168 * HOUR, cutoff])
    db.execute("""
        CREATE TEMP TABLE graph AS
        SELECT g.*, counts.graph_users
        FROM graph_top g JOIN (
            SELECT g.request_id, g.item_id, count(DISTINCT c.user_id) AS graph_users
            FROM graph_top g JOIN seeds s USING (request_id)
            JOIN contributions c ON c.item_id = g.item_id AND c.seed_id = s.seed_id
                 AND c.microcat_id = s.microcat_id AND c.region_id = s.region_id AND c.user_id <> s.user_id
            GROUP BY g.request_id, g.item_id
        ) counts USING (request_id, item_id)
    """)


def merge(db, cutoff):
    db.execute("""
        CREATE TEMP TABLE selected AS
        WITH novel AS (
            SELECT g.request_id, g.item_id FROM graph g ANTI JOIN pool p USING (request_id, item_id)
            QUALIFY row_number() OVER (PARTITION BY g.request_id ORDER BY graph_rank) <= 30
        ), fused AS (
            SELECT request_id, item_id, p.position AS old_rank, g.graph_rank,
                   g.graph_score, g.graph_users, g.graph_seeds,
                   coalesce(1.0 / (60 + p.position), 0) + coalesce(1.0 / (60 + g.graph_rank), 0) AS rrf_score,
                   CASE WHEN p.position <= 40 OR p.personal_rank IS NOT NULL THEN 0
                        WHEN p.position IS NULL THEN 1 ELSE 2 END AS priority
            FROM pool p FULL JOIN graph g USING (request_id, item_id)
            WHERE p.position IS NOT NULL OR EXISTS (
                SELECT 1 FROM novel n
                WHERE n.request_id = g.request_id AND n.item_id = g.item_id
            )
        ), kept AS (
            SELECT * EXCLUDE (priority) FROM fused
            QUALIFY row_number() OVER (
                PARTITION BY request_id ORDER BY priority, rrf_score DESC, item_id
            ) <= 100
        )
        SELECT *, row_number() OVER (PARTITION BY request_id ORDER BY rrf_score DESC, item_id) AS position
        FROM kept
    """)
    db.execute("""
        CREATE TEMP TABLE new_context AS
        WITH new_items AS (SELECT DISTINCT item_id FROM selected WHERE old_rank IS NULL)
        SELECT item_id, count(*) FILTER (WHERE event_type = 'view') AS daily_views,
               count(*) FILTER (WHERE event_type = 'first_text_message') AS daily_messages,
               ($2 - max(event_time_offset_us)) / $3 AS last_event_age_hours
        FROM history SEMI JOIN new_items USING (item_id)
        WHERE event_time_offset_us > $1 AND event_time_offset_us <= $2 GROUP BY item_id
    """, [cutoff - 24 * HOUR, cutoff, HOUR])
    expressions = (
        "(r.anchor_location_id = i.location_id)::INT",
        "coalesce(c.daily_views, 0)", "coalesce(c.daily_messages, 0)", "c.last_event_age_hours",
    )
    context = ", ".join(
        f"CASE WHEN s.old_rank IS NULL THEN {expr} ELSE p.{name} END AS {name}"
        for name, expr in zip(CONTEXT_FEATURES, expressions)
    )
    base = ", ".join(f"p.{name}" for name in FEATURES if name != "position")
    extras = ", ".join(f"s.{name}" for name in EXTRA)
    db.execute(f"""
        CREATE TEMP VIEW alternative AS
        SELECT s.request_id, r.user_id, r.anchor_item_id, r.microcat_id, r.region_id,
               s.item_id, s.position, {base}, {context}, {extras}
        FROM selected s JOIN requests r USING (request_id)
        LEFT JOIN pool p USING (request_id, item_id)
        LEFT JOIN items i USING (item_id)
        LEFT JOIN new_context c USING (item_id)
    """)


def diagnostics(db):
    result = db.execute("""
        WITH per_request AS (
            SELECT l.request_id, count(*) AS n, count(p.item_id) AS old_hits,
                   count(g.item_id) AS graph_hits, count(s.item_id) AS new_hits,
                   count(*) FILTER (WHERE p.item_id IS NOT NULL OR g.item_id IS NOT NULL) AS union_hits,
                   count(*) FILTER (WHERE p.item_id IS NULL AND g.item_id IS NOT NULL) AS graph_only,
                   count(*) FILTER (WHERE p.item_id IS NULL AND s.item_id IS NOT NULL) AS alt_only
            FROM labels l LEFT JOIN pool p USING (request_id, item_id)
            LEFT JOIN graph g USING (request_id, item_id)
            LEFT JOIN selected s USING (request_id, item_id)
            GROUP BY l.request_id
        )
        SELECT avg(old_hits / n), avg(graph_hits / n), avg(new_hits / n), avg(union_hits / n),
               coalesce(sum(graph_only), 0), coalesce(sum(alt_only), 0) FROM per_request
    """).fetchone()
    for name, value in zip(("pool@100", "graph@50", "alt@100", "union"), result[:4]):
        print(f"Recall {name} = {value:.6f}" if value is not None else f"Recall {name} = n/a")
    print(f"Новые попадания · graph {result[4]:,} · alt {result[5]:,}")


def run(hours, data_dir, output_dir):
    with connect(data_dir, output_dir / ".scratch" / f"graph_{hours}") as db:
        for name in ("requests", "pool", "contacts"):
            relation = db.read_parquet(str(output_dir / f"{name}_{hours}.parquet"))
            if name != "contacts":
                metadata = {"target", "n"}
                relation = relation.project(", ".join(c for c in relation.columns if c not in metadata))
            relation.create_view(name)
        retrieve(db, hours * HOUR)
        merge(db, hours * HOUR)
        label_file = output_dir / f"labels_{hours}.parquet"
        has_labels = label_file.is_file()
        if has_labels:
            db.read_parquet(str(label_file)).create_view("labels")
            diagnostics(db)
        extras = ", ".join(EXTRA)
        targets = f"""
            , (l.item_id IS NOT NULL)::UTINYINT AS target, coalesce(n.n, 0) AS n, {", ".join("a." + name for name in EXTRA)}
            FROM alternative a LEFT JOIN labels l USING (request_id, item_id)
            LEFT JOIN (SELECT request_id, count(*) AS n FROM labels GROUP BY request_id) n USING (request_id)
        """ if has_labels else " FROM alternative a"
        query = f"SELECT a.* EXCLUDE ({extras}) {targets}" if has_labels else "SELECT * FROM alternative"
        with TemporaryDirectory(dir=output_dir) as temporary:
            stage = Path(temporary)
            write_parquet(db, "SELECT * FROM graph ORDER BY request_id, graph_rank", stage / f"graph_{hours}.parquet")
            write_parquet(db, query + " ORDER BY request_id, position", stage / f"alt_{hours}.parquet")
            (stage / "graph.txt").write_text("\n".join(EXTRA) + "\n", encoding="utf-8")
            for path in stage.iterdir():
                path.replace(output_dir / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Альтернативные кандидаты по совместным просмотрам")
    parser.add_argument("--hours", required=True, type=int)
    parser.add_argument("--data-dir", type=Path, default=Path("../public_dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    if args.hours > 0:
        parser.error("--hours должен быть не больше 0")
    run(args.hours, args.data_dir, args.output_dir)
