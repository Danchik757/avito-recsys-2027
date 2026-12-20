from time import perf_counter

from main import HOUR


MODES = ("base", "short", "long", "forward", "fav", "message", "fav_message", "raw", "seed1", "seed4")
PAIR_MODES = MODES[:7]
MODE_IDS = {mode: index for index, mode in enumerate(MODES)}
SEED_PARTITIONS = 8


def mode_id(column):
    cases = " ".join(f"WHEN '{mode}' THEN {index}" for mode, index in MODE_IDS.items())
    return f"(CASE {column} {cases} END)::UTINYINT"


def prepare_graph(db, cutoff):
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
    sums = ", ".join(f"sum({mode}::INTEGER)::INTEGER AS {mode}" for mode in PAIR_MODES)
    maxima = ", ".join(f"max({mode}) AS {mode}" for mode in PAIR_MODES)
    started = perf_counter()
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
                   max(fav) AS fav, max(message) AS message, max(fav_message) AS fav_message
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
        print(f"Граф · события {part + 1}/8 · {perf_counter() - started:.1f} с", flush=True)
    db.execute("DROP TABLE wide_own_keys")
    build_neighbors(db, cutoff, start)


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
    db.execute("""
        CREATE TEMP TABLE wide_frequency AS
        SELECT item_id,pow(5 + count(*), 0.35) AS denominator
        FROM history SEMI JOIN wide_destinations USING (item_id)
        WHERE event_type = 'view' AND event_time_offset_us BETWEEN $1 AND $2
        GROUP BY item_id
    """, [start, cutoff])
    db.execute("DROP TABLE wide_destinations")

    sums = ", ".join(f"sum({mode})::INTEGER AS {mode}" for mode in PAIR_MODES)
    columns = ", ".join((*PAIR_MODES, "raw"))
    started = perf_counter()
    for part in range(SEED_PARTITIONS):
        action = "CREATE TEMP TABLE wide_neighbors AS" if part == 0 else "INSERT INTO wide_neighbors"
        db.execute(f"""
            {action}
            WITH totals AS (
                SELECT microcat_id,region_id,seed_id,item_id,{sums}
                FROM wide_edges SEMI JOIN wide_items USING (item_id,microcat_id,region_id)
                WHERE hash(seed_id) % $1 = $2
                GROUP BY microcat_id,region_id,seed_id,item_id
            ), variants AS (
                UNPIVOT (SELECT *,base AS raw FROM totals) ON {columns} INTO NAME mode VALUE users
            ), normalized AS (
                SELECT v.* REPLACE ({mode_id("v.mode")} AS mode),
                       CASE WHEN v.mode = 'raw' THEN 1.0
                            ELSE coalesce(f.denominator,pow(5,0.35)) END AS denominator
                FROM variants v LEFT JOIN wide_frequency f USING (item_id)
                WHERE v.users > 0
            )
            SELECT * EXCLUDE (denominator) FROM normalized
            QUALIFY row_number() OVER (PARTITION BY seed_id,microcat_id,region_id,mode
                                       ORDER BY users / denominator DESC,item_id) <= 50
        """, [SEED_PARTITIONS, part])
        print(f"Граф · соседи {part + 1}/{SEED_PARTITIONS} · {perf_counter() - started:.1f} с", flush=True)
    for name in ("wide_edges", "wide_items", "wide_groups", "wide_seed_items"):
        db.execute(f"DROP TABLE {name}")


def rank_batch(db):
    own = ", ".join(PAIR_MODES)
    ranks = ", ".join(f"max(rank) FILTER (WHERE mode = {MODE_IDS[mode]}) AS wide_rank_{mode}" for mode in MODES)
    diagnostic_top = " OR ".join(f"wide_rank_{mode} <= 100" for mode in MODES)
    query = f"""
        WITH scoped_own AS (
            SELECT o.* FROM wide_own o
            SEMI JOIN batch r USING (user_id, microcat_id, region_id)
        ), own AS (
            SELECT * REPLACE ({mode_id("mode")} AS mode)
            FROM (UNPIVOT scoped_own ON {own} INTO NAME mode VALUE seen)
        ), supports AS (
            SELECT s.request_id, n.item_id, s.seed_rank, n.mode,
                   (n.users - coalesce(o.seen, false)::INT) AS users,
                   ((n.users - coalesce(o.seen, false)::INT) * s.seed_weight /
                    CASE WHEN n.mode = {MODE_IDS["raw"]} THEN 1.0
                         ELSE coalesce(f.denominator,pow(5,0.35)) END)
                         ::DECIMAL(30, 12) AS points
            FROM batch r JOIN wide_seeds s USING (request_id)
            JOIN wide_neighbors n
              ON n.seed_id=s.seed_id AND n.microcat_id=s.microcat_id AND n.region_id=s.region_id
            ANTI JOIN contacts c ON c.user_id = s.user_id AND c.item_id = n.item_id
            LEFT JOIN own o ON o.user_id = s.user_id AND o.seed_id = s.seed_id AND o.item_id = n.item_id
                 AND o.microcat_id = s.microcat_id AND o.region_id = s.region_id
                 AND o.mode = CASE WHEN n.mode = {MODE_IDS["raw"]} THEN {MODE_IDS["base"]} ELSE n.mode END
            LEFT JOIN wide_frequency f ON f.item_id = n.item_id
            WHERE n.item_id <> r.anchor_item_id AND n.users > coalesce(o.seen, false)::INT
        ), scores AS (
            SELECT request_id, item_id, mode, sum(points) AS score, count(*) AS seeds, max(users) AS users
            FROM supports GROUP BY request_id, item_id, mode
            UNION ALL
            SELECT request_id, item_id, {MODE_IDS["seed1"]}, sum(points), count(*), max(users)
            FROM supports WHERE mode = {MODE_IDS["base"]} AND seed_rank <= 1 GROUP BY request_id, item_id
            UNION ALL
            SELECT request_id, item_id, {MODE_IDS["seed4"]}, sum(points), count(*), max(users)
            FROM supports WHERE mode = {MODE_IDS["base"]} AND seed_rank <= 4 GROUP BY request_id, item_id
        ), ranked AS (
            SELECT *, row_number() OVER (
                PARTITION BY request_id, mode ORDER BY score DESC, item_id
            ) AS rank
            FROM scores QUALIFY rank <= 500
        ), fused AS (
            SELECT request_id, item_id, {ranks},
                   max(score) FILTER (WHERE mode = {MODE_IDS["base"]})::DOUBLE AS wide_base_score,
                   max(seeds) FILTER (WHERE mode = {MODE_IDS["base"]}) AS wide_base_seeds,
                   max(users) FILTER (WHERE mode = {MODE_IDS["base"]}) AS wide_base_users,
                   count(*) AS wide_sources,
                   sum((1.0 / (60 + rank))::DECIMAL(24, 14))::DOUBLE AS wide_rrf
            FROM ranked GROUP BY request_id, item_id
        )
        SELECT request_id, item_id, row_number() OVER (
                   PARTITION BY request_id ORDER BY wide_rrf DESC, item_id
               ) AS multi_rank, * EXCLUDE (request_id, item_id)
        FROM fused QUALIFY multi_rank <= 500 OR {diagnostic_top}
    """
    db.execute(f"CREATE OR REPLACE TEMP TABLE wide_graph AS {query}")
