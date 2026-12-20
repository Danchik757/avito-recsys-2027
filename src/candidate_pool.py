import enrich
from main import HOUR, write_parquet

RETRIEVAL_SOURCES = ("bm25", "tfidf", "cosine", "userknn", "rp3beta", "p3alpha", "ease")
LEGACY_WEIGHT = 1.4


def prepare_support(db, cutoff):
    # ограничиваем только отбор кандидатов
    db.execute("""
        CREATE TEMP TABLE item_popularity AS
        WITH visitors AS (
            SELECT item_id,user_id,max(
                CASE event_type WHEN 'first_text_message' THEN 3 WHEN 'favorite' THEN 2 ELSE 1 END
            ) AS signal
            FROM history SEMI JOIN items USING (item_id)
            WHERE event_time_offset_us > $1 AND event_time_offset_us <= $2
            GROUP BY item_id,user_id
        ), counts AS (
            SELECT item_id,count(*) FILTER (WHERE signal=3) AS messages,
                   count(*) FILTER (WHERE signal=2) AS favorites,
                   count(*) FILTER (WHERE signal=1) AS views
            FROM visitors GROUP BY item_id
        )
        SELECT *,row_number() OVER (PARTITION BY microcat_id,region_id
                      ORDER BY messages DESC,favorites DESC,views DESC,item_id) AS popular_rank
        FROM counts JOIN items USING (item_id)
    """, [cutoff - 72 * HOUR, cutoff])
    db.execute("""
        CREATE TEMP TABLE personal_support AS
        WITH pairs AS (
            SELECT h.user_id,h.item_id,max(event_time_offset_us) AS latest,
                   count(*) FILTER (WHERE event_type='view') AS personal_views,
                   bool_or(event_type='favorite')::INT AS personal_favorite
            FROM history h
            SEMI JOIN (SELECT DISTINCT user_id FROM requests) r USING (user_id)
            SEMI JOIN items i USING (item_id)
            WHERE event_time_offset_us > $1 AND event_time_offset_us <= $2
              AND event_type IN ('view','favorite')
            GROUP BY h.user_id,h.item_id
        ), scored AS (
            SELECT *,($2-latest)/$3 AS age_hours,
                   (1 + 1.5*personal_favorite + 0.6*ln(personal_views+1))
                     / pow(1 + ($2-latest)/$4,0.65) AS score
            FROM pairs JOIN items USING (item_id)
            SEMI JOIN requests USING (user_id,microcat_id,region_id)
            ANTI JOIN contacts USING (user_id,item_id)
        )
        SELECT *,row_number() OVER (PARTITION BY user_id,microcat_id,region_id
                   ORDER BY score DESC,latest DESC,item_id) AS personal_rank
        FROM scored
    """, [cutoff - 21 * 24 * HOUR, cutoff, HOUR, 24 * HOUR])
    db.execute("""
        CREATE TEMP TABLE recent_group_events AS
        SELECT h.user_id,h.microcat_id,h.region_id,h.item_id,h.event_type,h.event_time_offset_us
        FROM history h SEMI JOIN request_groups USING (microcat_id,region_id)
        WHERE event_time_offset_us > $1 AND event_time_offset_us <= $2
    """, [cutoff - 7 * 24 * HOUR, cutoff])
    db.execute("""
        CREATE TEMP TABLE item_context_full AS
        SELECT h.item_id,
               count(*) FILTER (WHERE event_type='view') AS destination_views,
               count(*) FILTER (WHERE event_type='view' AND event_time_offset_us>$3) AS daily_views,
               count(*) FILTER (WHERE event_type='first_text_message' AND event_time_offset_us>$3) AS daily_messages,
               count(*) FILTER (WHERE event_type='view' AND event_time_offset_us>$4) AS views_6h,
               count(*) FILTER (WHERE event_type='first_text_message' AND event_time_offset_us>$4) AS messages_6h,
               ($2-max(event_time_offset_us) FILTER (WHERE event_time_offset_us>$3))/$5 AS last_event_age_hours
        FROM history h SEMI JOIN items USING (item_id)
        WHERE event_time_offset_us > $1 AND event_time_offset_us <= $2
        GROUP BY h.item_id
    """, [
        cutoff - 7 * 24 * HOUR, cutoff, cutoff - 24 * HOUR, cutoff - 6 * HOUR, HOUR
    ])
    db.execute("""
        CREATE TEMP TABLE neighbor_support AS
        WITH sequence AS (
            SELECT user_id,microcat_id,region_id,item_id,event_type,event_time_offset_us AS t,
                   list(struct_pack(id := item_id,t := event_time_offset_us,
                          w := CASE event_type WHEN 'first_text_message' THEN 8
                                               WHEN 'favorite' THEN 3 ELSE 1 END))
                   OVER (PARTITION BY user_id,microcat_id,region_id
                         ORDER BY event_time_offset_us,item_id,event_type
                         ROWS BETWEEN 1 FOLLOWING AND 3 FOLLOWING) AS next_events
            FROM recent_group_events
        ), edges AS (
            SELECT s.user_id,s.microcat_id,s.region_id,s.item_id AS anchor_item_id,s.t,
                   unnest(next_events) AS dst
            FROM sequence s
            SEMI JOIN requests r ON r.anchor_item_id=s.item_id AND r.microcat_id=s.microcat_id
                AND r.region_id=s.region_id
            WHERE s.event_type='view'
        ), contributions AS (
            SELECT user_id,anchor_item_id,e.microcat_id,e.region_id,i.item_id,max(dst.w) AS weight
            FROM edges e JOIN items i ON i.item_id=e.dst.id AND i.microcat_id=e.microcat_id
                 AND i.region_id=e.region_id
            WHERE dst.id<>anchor_item_id AND dst.t<=e.t+$1
            GROUP BY user_id,anchor_item_id,e.microcat_id,e.region_id,i.item_id
        ), pairs AS (
            SELECT anchor_item_id,microcat_id,region_id,item_id,sum(weight) AS pair_weight
            FROM contributions GROUP BY anchor_item_id,microcat_id,region_id,item_id
        )
        SELECT p.*,row_number() OVER (PARTITION BY anchor_item_id,microcat_id,region_id
                   ORDER BY pair_weight / pow(5 + coalesce(c.destination_views,0),0.35) DESC,item_id)
                     AS neighbor_rank
        FROM pairs p LEFT JOIN item_context_full c USING (item_id)
    """, [24 * HOUR])
    db.execute("DROP TABLE recent_group_events")
    db.execute("""
        CREATE TEMP TABLE item_sources AS
        SELECT i.*, p.popular_rank,
               row_number() OVER (PARTITION BY microcat_id,region_id
                        ORDER BY p.popular_rank NULLS LAST,item_id) AS group_rank,
               CASE WHEN i.location_id IS NOT NULL AND p.popular_rank IS NOT NULL THEN
                   row_number() OVER (PARTITION BY microcat_id,region_id,location_id
                        ORDER BY p.popular_rank NULLS LAST,item_id) END AS local_rank,
               CASE WHEN coalesce(views_6h + messages_6h,0)>0 THEN
                   row_number() OVER (PARTITION BY microcat_id,region_id
                       ORDER BY (views_6h + 4.0*messages_6h) /
                               sqrt(5 + daily_views + 4.0*daily_messages) DESC NULLS LAST,item_id)
                   END AS trend_rank
        FROM items i LEFT JOIN (SELECT item_id,popular_rank FROM item_popularity) p USING (item_id)
        LEFT JOIN item_context_full c USING (item_id)
    """)


def assemble_pool(db, legacy_path):
    names = {name: 0.35 for name in RETRIEVAL_SOURCES}
    names["legacy_wide"] = LEGACY_WEIGHT
    db.read_parquet(str(legacy_path)).create_view("legacy_rankings")
    db.execute("""
        CREATE OR REPLACE TEMP VIEW retrieval AS
        SELECT request_id,item_id,source,score,source_rank FROM retrieval_sources
        UNION ALL
        SELECT request_id,item_id,'legacy_wide',1.0/(60+position),position
        FROM legacy_rankings WHERE position<=200
    """)
    db.execute("""
        CREATE OR REPLACE TEMP TABLE graph_sources AS
        SELECT r.request_id,r.item_id,r.source,min(r.source_rank) AS source_rank,max(r.score) AS score
        FROM retrieval r JOIN requests q USING (request_id)
        SEMI JOIN items i ON i.item_id=r.item_id AND i.microcat_id=q.microcat_id AND i.region_id=q.region_id
        ANTI JOIN contacts c ON c.user_id=q.user_id AND c.item_id=r.item_id
        WHERE r.item_id<>q.anchor_item_id
        GROUP BY r.request_id,r.item_id,r.source
    """)
    graph_columns = ", ".join(
        f"min(source_rank) FILTER (WHERE source='{name}') AS {name}_rank, "
        f"max(score) FILTER (WHERE source='{name}') AS {name}_score" for name in names
    )
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE graph_wide AS SELECT request_id,item_id,{graph_columns}
        FROM graph_sources GROUP BY request_id,item_id
    """)
    weights = {"baseline": 2.0, "popular": 0.7, "personal": 2.4, "neighbor": 0.8,
               "local": 0.55, "trend": 0.45, **names}
    rrf = " + ".join(f"coalesce({weight}/(60+n.{name}_rank),0.0)" for name, weight in weights.items())
    all_ranks = ", ".join(f"n.{name}_rank" for name in weights)
    graph_scores = ", ".join(f"g.{name}_score" for name in names)
    counts = " + ".join(f"(n.{name}_rank IS NOT NULL)::INT" for name in weights)
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE nominated AS
        WITH source_keys AS (
            SELECT request_id,item_id FROM baseline
            UNION SELECT request_id,item_id FROM graph_wide
            UNION SELECT r.request_id,s.item_id
                  FROM requests r JOIN item_sources s USING (microcat_id,region_id)
                  WHERE s.group_rank<=600 OR s.trend_rank<=150
                     OR (r.anchor_location_id=s.location_id AND s.local_rank<=120)
            UNION SELECT r.request_id,p.item_id
                  FROM requests r JOIN personal_support p USING (user_id,microcat_id,region_id)
                  WHERE p.personal_rank<=80
            UNION SELECT r.request_id,p.item_id
                  FROM requests r JOIN neighbor_support p USING (anchor_item_id,microcat_id,region_id)
                  WHERE p.neighbor_rank<=60
        )
        SELECT r.request_id,r.user_id,r.anchor_item_id,r.anchor_location_id,r.microcat_id,r.region_id,
               k.item_id, b.position AS baseline_rank,
               s.popular_rank AS full_popular_rank,p.personal_rank AS full_personal_rank,
               w.neighbor_rank AS full_neighbor_rank,
               CASE WHEN s.popular_rank<=150 THEN s.popular_rank END AS popular_rank,
               CASE WHEN p.personal_rank<=80 THEN p.personal_rank END AS personal_rank,
               CASE WHEN w.neighbor_rank<=60 THEN w.neighbor_rank END AS neighbor_rank,
               CASE WHEN r.anchor_location_id=s.location_id AND s.local_rank<=120 THEN s.local_rank END AS local_rank,
               CASE WHEN s.trend_rank<=150 THEN s.trend_rank END AS trend_rank,
               s.group_rank, CASE WHEN s.group_rank<=600 THEN s.group_rank END AS group_source_rank,s.location_id,
               coalesce(p.personal_views,0) AS personal_views,
               coalesce(p.personal_favorite,0) AS personal_favorite,p.age_hours,
               coalesce(v.messages,0) AS messages,coalesce(v.favorites,0) AS favorites,coalesce(v.views,0) AS views,
               coalesce(w.pair_weight,0)::DOUBLE AS pair_weight,
               coalesce(c.destination_views,0) AS destination_views,
               (r.anchor_location_id=s.location_id)::INT AS same_location,
               coalesce(c.daily_views,0) AS daily_views,coalesce(c.daily_messages,0) AS daily_messages,
               c.last_event_age_hours,{", ".join(f"g.{name}_rank" for name in names)}
        FROM source_keys k JOIN requests r USING (request_id)
        JOIN item_sources s ON s.item_id=k.item_id AND s.microcat_id=r.microcat_id AND s.region_id=r.region_id
        ANTI JOIN contacts a ON a.user_id=r.user_id AND a.item_id=k.item_id
        LEFT JOIN baseline b ON b.request_id=k.request_id AND b.item_id=k.item_id
        LEFT JOIN personal_support p ON p.user_id=r.user_id AND p.item_id=k.item_id
        LEFT JOIN neighbor_support w ON w.anchor_item_id=r.anchor_item_id AND w.item_id=k.item_id
                                    AND w.microcat_id=r.microcat_id AND w.region_id=r.region_id
        LEFT JOIN item_popularity v ON v.item_id=k.item_id
        LEFT JOIN item_context_full c ON c.item_id=k.item_id
        LEFT JOIN graph_wide g ON g.request_id=k.request_id AND g.item_id=k.item_id
        WHERE k.item_id<>r.anchor_item_id
    """)
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE pool AS
        WITH fused AS (
            SELECT n.*, {graph_scores}, {rrf} + coalesce(0.4/(60+n.group_source_rank),0.0) AS fusion_score,
                   (n.group_source_rank IS NOT NULL)::INT + {counts} AS source_count,
                   least({all_ranks},n.group_source_rank) AS min_source_rank,
                   greatest({all_ranks},n.group_source_rank) AS max_source_rank,
                   (coalesce(n.group_source_rank,0) + {" + ".join(f"coalesce(n.{name}_rank,0)" for name in weights)}) /
                         nullif((n.group_source_rank IS NOT NULL)::INT + {counts},0)::DOUBLE AS mean_source_rank
            FROM nominated n LEFT JOIN graph_wide g USING (request_id,item_id)
        )
        SELECT *,row_number() OVER (PARTITION BY request_id ORDER BY
                        (coalesce(baseline_rank<=60,false) OR personal_rank IS NOT NULL) DESC,
                        fusion_score DESC,item_id) AS position
        FROM fused QUALIFY position<=500
    """)


def expand(db, root, hour):
    cutoff = hour * HOUR
    for name in ("requests", "baseline", "contacts", "items"):
        db.read_parquet(str(root / f"{name}_{hour}.parquet")).create_view(name)
    db.execute("""
        CREATE TEMP VIEW active_requests AS SELECT * FROM requests;
        CREATE TEMP TABLE request_groups AS SELECT DISTINCT microcat_id,region_id FROM requests
    """)
    db.execute("""
        CREATE TEMP TABLE retrieval_sources AS
        SELECT request_id,item_id,source,score,source_rank FROM read_parquet(?)
    """, [str(root / f"retrieval_{hour}.parquet")])
    prepare_support(db, cutoff)
    assemble_pool(db, root / f"wider_{hour}.parquet")
    if not db.execute("SELECT 1 FROM graph_sources WHERE source <> 'legacy_wide' LIMIT 1").fetchone():
        raise ValueError("нет кандидатов")
    enrich.prepare_features(db, cutoff)
    ref = root / f"wider_latent_{hour}.parquet"
    columns = db.read_parquet(str(ref)).columns
    extra = ", ".join(f'l."{c}" AS "ref_{c}"' for c in columns
                      if not c.endswith("_id") and c not in {"target", "n", "label"})
    write_parquet(db, f"""
        SELECT e.*, {extra}
        FROM ({enrich.enriched_query()}) e LEFT JOIN read_parquet($3) l USING (request_id,item_id)
        ORDER BY e.request_id,e.position
    """, root / f"augmented_{hour}.parquet", (cutoff, HOUR, str(ref)))
