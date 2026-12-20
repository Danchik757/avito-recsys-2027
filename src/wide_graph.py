from main import HOUR


MODES = ("base", "short", "long", "forward", "fav", "message", "fav_message", "raw", "seed1", "seed4")
PAIR_MODES = MODES[:8]


def build(db, cutoff):
    start = cutoff - 168 * HOUR
    db.execute("""
        CREATE TEMP TABLE wide_seeds AS
        WITH behavior AS (
            SELECT r.request_id, h.item_id,
                   max(h.event_time_offset_us) FILTER (WHERE h.event_type = 'view') AS viewed_at,
                   count(*) FILTER (WHERE h.event_type = 'view') AS views,
                   count(*) FILTER (WHERE h.event_type = 'favorite') AS favorites
            FROM history h JOIN requests r USING (user_id, microcat_id, region_id)
            WHERE h.event_time_offset_us BETWEEN $1 AND $2
              AND h.event_type IN ('view', 'favorite')
            GROUP BY r.request_id, h.item_id
            HAVING views > 0
        )
        SELECT r.request_id, r.user_id, r.microcat_id, r.region_id, b.item_id AS seed_id,
               exp((b.viewed_at - $2) / $3) * (1 + ln(b.views) + 1.5 * (b.favorites > 0)::INT) AS seed_weight,
               row_number() OVER (PARTITION BY r.request_id ORDER BY b.viewed_at DESC, b.item_id) AS seed_rank
        FROM behavior b JOIN requests r USING (request_id)
        QUALIFY seed_rank <= 15
    """, [start, cutoff, 72 * HOUR])
    db.execute("""
        CREATE TEMP TABLE wide_seed_items AS SELECT DISTINCT seed_id, microcat_id, region_id FROM wide_seeds;
        CREATE TEMP TABLE wide_groups AS SELECT DISTINCT microcat_id, region_id FROM wide_seed_items;
        CREATE TEMP TABLE wide_own_keys AS
        SELECT DISTINCT user_id, seed_id, microcat_id, region_id FROM wide_seeds
    """)
    sums = ", ".join(f"sum({mode}::BIGINT) AS {mode}" for mode in PAIR_MODES)
    maxima = ", ".join(f"max({mode}) AS {mode}" for mode in PAIR_MODES)
    for part in range(8):
        db.execute("""
            CREATE OR REPLACE TEMP TABLE wide_part AS
            WITH sequence AS (
                SELECT h.user_id, h.item_id, h.microcat_id, h.region_id, h.event_time_offset_us,
                       h.event_type,
                       list(struct_pack(id := h.item_id, t := h.event_time_offset_us, kind := h.event_type))
                           OVER (w ROWS BETWEEN 5 PRECEDING AND 5 FOLLOWING) AS neighbors
                FROM history h SEMI JOIN wide_groups USING (microcat_id, region_id)
                WHERE h.event_time_offset_us BETWEEN $1 AND $2
                  AND h.event_type IN ('view', 'favorite', 'first_text_message')
                  AND h.user_id IS NOT NULL AND hash(h.user_id) % 8 = $3
                WINDOW w AS (PARTITION BY h.user_id, h.microcat_id, h.region_id
                             ORDER BY h.event_time_offset_us, h.item_id, h.event_type)
            ), transitions AS (
                SELECT s.user_id, s.microcat_id, s.region_id, s.item_id AS seed_id,
                       s.event_type AS source_kind, s.event_time_offset_us AS source_time,
                       unnest(s.neighbors) AS dst
                FROM sequence s SEMI JOIN wide_seed_items a
                  ON a.seed_id = s.item_id AND a.microcat_id = s.microcat_id AND a.region_id = s.region_id
                WHERE s.event_type IN ('view', 'favorite')
            ), flags AS (
                SELECT user_id, microcat_id, region_id, seed_id, dst.id AS item_id,
                       source_kind = 'view' AND dst.kind = 'view' AS vv,
                       dst.t > source_time AS forward_time, abs(dst.t - source_time) AS dt,
                       (source_kind = 'view' AND dst.kind = 'favorite') AS vf,
                       (source_kind = 'view' AND dst.kind = 'first_text_message') AS vm,
                       (source_kind = 'favorite' AND dst.kind = 'first_text_message') AS fm
                FROM transitions
                WHERE dst.id <> seed_id AND abs(dst.t - source_time) <= 24 * $4
            ), pairs AS (
                SELECT user_id, microcat_id, region_id, seed_id, item_id,
                       vv AND dt <= 6 * $4 AS base,
                       vv AND dt <= $4 // 2 AS short,
                       vv AS long,
                       vv AND forward_time AND dt <= 6 * $4 AS forward,
                       vf AND forward_time AND dt <= 6 * $4 AS fav,
                       vm AND forward_time AND dt <= 6 * $4 AS message,
                       fm AND forward_time AND dt <= 6 * $4 AS fav_message
                FROM flags
            )
            SELECT user_id, microcat_id, region_id, seed_id, item_id,
                   max(base) AS base, max(short) AS short, max(long) AS long, max(forward) AS forward,
                   max(fav) AS fav, max(message) AS message, max(fav_message) AS fav_message, max(base) AS raw
            FROM pairs
            WHERE long OR fav OR message OR fav_message
            GROUP BY user_id, microcat_id, region_id, seed_id, item_id
        """, [start, cutoff, part, HOUR])
        edge_sql = f"""
            SELECT microcat_id, region_id, seed_id, item_id, {sums}
            FROM wide_part GROUP BY microcat_id, region_id, seed_id, item_id
        """
        own_sql = f"""
            SELECT user_id, microcat_id, region_id, seed_id, item_id, {maxima}
            FROM wide_part SEMI JOIN wide_own_keys USING (user_id, microcat_id, region_id, seed_id)
            GROUP BY user_id, microcat_id, region_id, seed_id, item_id
        """
        if part == 0:
            db.execute(f"CREATE TEMP TABLE wide_edges AS {edge_sql}")
            db.execute(f"CREATE TEMP TABLE wide_own AS {own_sql}")
        else:
            db.execute(f"INSERT INTO wide_edges {edge_sql}")
            db.execute(f"INSERT INTO wide_own {own_sql}")
        db.execute("DROP TABLE wide_part")
    db.execute("DROP TABLE wide_own_keys")
    build_neighbors(db, cutoff, start)
    rank_requests(db)


def build_neighbors(db, cutoff, start):
    db.execute("CREATE TEMP TABLE wide_destinations AS SELECT DISTINCT item_id FROM wide_edges")
    if cutoff == 0:
        db.execute("""
            CREATE TEMP TABLE wide_items AS
            SELECT item_id, microcat_id, region_id FROM catalog SEMI JOIN wide_destinations USING (item_id)
        """)
    else:
        db.execute("""
            CREATE TEMP TABLE wide_items AS
            WITH metadata AS (
                SELECT item_id, arg_max(struct_pack(mc := microcat_id, rg := region_id),
                                struct_pack(t := event_time_offset_us, mc := microcat_id,
                                            rg := region_id, loc := location_id)) AS meta
                FROM history SEMI JOIN wide_destinations USING (item_id)
                WHERE event_time_offset_us <= $1 GROUP BY item_id
            )
            SELECT item_id, meta.mc AS microcat_id, meta.rg AS region_id FROM metadata
        """, [cutoff])
    sums = ", ".join(f"sum({mode}) AS {mode}" for mode in PAIR_MODES)
    columns = ", ".join(PAIR_MODES)
    db.execute(f"""
        CREATE TEMP TABLE wide_neighbors AS
        WITH frequency AS (
            SELECT item_id, count(*) AS views FROM history SEMI JOIN wide_destinations USING (item_id)
            WHERE event_type = 'view' AND event_time_offset_us BETWEEN $1 AND $2 GROUP BY item_id
        ), totals AS (
            SELECT microcat_id, region_id, seed_id, item_id, {sums}
            FROM wide_edges SEMI JOIN wide_items USING (item_id, microcat_id, region_id)
            GROUP BY microcat_id, region_id, seed_id, item_id
        ), variants AS (
            UNPIVOT totals ON {columns} INTO NAME mode VALUE users
        ), normalized AS (
            SELECT v.*, CASE WHEN v.mode = 'raw' THEN 1.0
                        ELSE pow(5 + coalesce(f.views, 0), 0.35) END AS denominator
            FROM variants v LEFT JOIN frequency f USING (item_id)
            WHERE v.users > 0
        )
        SELECT * FROM normalized
        QUALIFY row_number() OVER (PARTITION BY seed_id, microcat_id, region_id, mode
                                   ORDER BY users / denominator DESC, item_id) <= 50
    """, [start, cutoff])
    for name in ("wide_edges", "wide_items", "wide_destinations", "wide_groups", "wide_seed_items"):
        db.execute(f"DROP TABLE {name}")


def rank_requests(db):
    own = ", ".join(PAIR_MODES)
    ranks = ", ".join(f"max(rank) FILTER (WHERE mode = '{mode}') AS wide_rank_{mode}" for mode in MODES)
    diagnostic_top = " OR ".join(f"wide_rank_{mode} <= 100" for mode in MODES)
    # Считаем ранги порциями, сохраняя все запросы пользователя в одной порции.
    request_count = db.execute("SELECT count(*) FROM requests").fetchone()[0]
    partitions = max(1, (request_count + 1999) // 2000)
    query = f"""
        WITH scoped_own AS (
            SELECT * FROM wide_own WHERE hash(user_id) % $1 = $2
        ), own AS (
            UNPIVOT scoped_own ON {own} INTO NAME mode VALUE seen
        ), supports AS (
            SELECT s.request_id, n.item_id, s.seed_rank, n.mode,
                   (n.users - coalesce(o.seen, false)::INT) AS users,
                   ((n.users - coalesce(o.seen, false)::INT) * s.seed_weight / n.denominator)
                         ::DECIMAL(30, 12) AS points
            FROM wide_seeds s JOIN wide_neighbors n USING (seed_id, microcat_id, region_id)
            JOIN requests r USING (request_id)
            ANTI JOIN contacts c ON c.user_id = s.user_id AND c.item_id = n.item_id
            LEFT JOIN own o ON o.user_id = s.user_id AND o.seed_id = s.seed_id AND o.item_id = n.item_id
                 AND o.microcat_id = s.microcat_id AND o.region_id = s.region_id AND o.mode = n.mode
            WHERE hash(s.user_id) % $1 = $2
              AND n.item_id <> r.anchor_item_id AND n.users > coalesce(o.seen, false)::INT
        ), scores AS (
            SELECT request_id, item_id, mode, sum(points) AS score, count(*) AS seeds, max(users) AS users
            FROM supports GROUP BY request_id, item_id, mode
            UNION ALL
            SELECT request_id, item_id, 'seed1', sum(points), count(*), max(users)
            FROM supports WHERE mode = 'base' AND seed_rank <= 1 GROUP BY request_id, item_id
            UNION ALL
            SELECT request_id, item_id, 'seed4', sum(points), count(*), max(users)
            FROM supports WHERE mode = 'base' AND seed_rank <= 4 GROUP BY request_id, item_id
        ), ranked AS (
            SELECT *, row_number() OVER (
                PARTITION BY request_id, mode ORDER BY score DESC, item_id
            ) AS rank
            FROM scores QUALIFY rank <= 500
        ), fused AS (
            SELECT request_id, item_id, {ranks},
                   max(score) FILTER (WHERE mode = 'base')::DOUBLE AS wide_base_score,
                   max(seeds) FILTER (WHERE mode = 'base') AS wide_base_seeds,
                   max(users) FILTER (WHERE mode = 'base') AS wide_base_users,
                   count(*) AS wide_sources,
                   sum((1.0 / (60 + rank))::DECIMAL(24, 14))::DOUBLE AS wide_rrf
            FROM ranked GROUP BY request_id, item_id
        )
        SELECT request_id, item_id, row_number() OVER (
                   PARTITION BY request_id ORDER BY wide_rrf DESC, item_id
               ) AS multi_rank, * EXCLUDE (request_id, item_id)
        FROM fused QUALIFY multi_rank <= 500 OR {diagnostic_top}
    """
    for part in range(partitions):
        command = "CREATE TEMP TABLE wide_graph AS" if part == 0 else "INSERT INTO wide_graph"
        db.execute(f"{command} {query}", [partitions, part])
    for name in ("wide_seeds", "wide_neighbors", "wide_own"):
        db.execute(f"DROP TABLE {name}")
