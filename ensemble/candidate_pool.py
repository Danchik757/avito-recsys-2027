"""Reproduce the original Hybrid retrieval and calculate features for expanded pools."""
import argparse
import sys
from pathlib import Path
from time import perf_counter, sleep

from prepare_cached import MICROCATEGORIES

HOUR = 3_600_000_000


def copy(db, query, path, params=()):
    partial = path.with_suffix(".partial")
    db.execute(f"COPY ({query}) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [*params, str(partial)])
    partial.replace(path)


def control_requests(db, project, hours, out, sealed):
    cutoff = hours * HOUR
    elapsed = perf_counter()
    setup_control_snapshot(db, cutoff)
    db.execute("SELECT EXISTS (FROM requests)").fetchone()
    print(f"{hours} snapshot · {perf_counter() - elapsed:.1f}s", flush=True)
    project.prepare_contacts(db, cutoff)
    import validation
    validation.prepare_labels(db, cutoff)
    copy(db, """
        SELECT r.*, l.n FROM active_requests r JOIN label_counts l USING (request_id)
        ORDER BY request_id
    """, out / f"requests_{hours}.parquet")
    sealed.mkdir(parents=True, exist_ok=True)
    copy(db, "SELECT * FROM labels", sealed / f"labels_{hours}.parquet")
    db.execute("CREATE OR REPLACE TEMP TABLE cohort_requests AS SELECT * FROM active_requests")
    db.execute("CREATE OR REPLACE TEMP VIEW active_requests AS SELECT * FROM cohort_requests")
    db.execute("DROP TABLE labels")
    print(f"{hours} control inputs ready · {perf_counter() - elapsed:.1f}s", flush=True)


def setup_control_snapshot(db, cutoff):
    # The canonical metadata is read from the latest event, across all categories.
    db.execute(f"""
        CREATE TEMP TABLE possible_items AS
        SELECT DISTINCT item_id FROM history
        WHERE microcat_id IN {MICROCATEGORIES} AND event_time_offset_us <= $1
    """, [cutoff])
    db.execute(f"""
        CREATE TEMP TABLE items AS
        SELECT item_id, meta.mc AS microcat_id, meta.rg AS region_id, meta.loc AS location_id
        FROM (
            SELECT item_id,
                   arg_max(struct_pack(mc := microcat_id, rg := region_id, loc := location_id),
                           struct_pack(t := event_time_offset_us,
                                       mc := microcat_id, rg := region_id, loc := location_id)) AS meta
            FROM history SEMI JOIN possible_items USING (item_id)
            WHERE event_time_offset_us <= $1 GROUP BY item_id
        )
    """, [cutoff])
    db.execute("DROP TABLE possible_items")
    db.execute(f"""
        CREATE TEMP TABLE requests AS
        WITH anchors AS (
            SELECT user_id, microcat_id, region_id,
                   arg_max(item_id, struct_pack(t := event_time_offset_us,
                                                i := -CAST(item_id AS HUGEINT))) AS anchor_item_id
            FROM history
            WHERE event_time_offset_us BETWEEN $1 AND $2
              AND event_type = 'view' AND region_id IS NOT NULL AND microcat_id IN {MICROCATEGORIES}
            GROUP BY user_id, microcat_id, region_id
        )
        SELECT row_number() OVER (ORDER BY a.user_id, a.microcat_id, a.region_id) AS request_id,
               a.*, i.location_id AS anchor_location_id
        FROM anchors a LEFT JOIN items i ON i.item_id = a.anchor_item_id
    """, [cutoff - 6 * HOUR, cutoff])


def control_baseline(db, project, hours, out):
    cutoff = hours * HOUR
    project.prepare_candidates(db, cutoff, ("hybrid",))
    project.prepare_fallback(db)
    project.prepare_item_context(db, cutoff)
    save_baseline(db, project, hours, out)


def save_baseline(db, project, hours, out):
    n = project.prepare_batches(db)
    if n > project.BATCH_SIZE:
        raise ValueError(f"{n} positive control requests exceed one baseline batch")
    project.set_batch(db, 0)
    project.rank_batch(db, "hybrid", 100, extended=True)
    copy(db, """
        SELECT b.request_id,b.user_id,b.anchor_item_id,b.microcat_id,b.region_id,
               a.* EXCLUDE (request_id)
        FROM ranked a JOIN batch b USING (request_id)
        ORDER BY request_id, position
    """, out / f"baseline_{hours}.parquet")


RETRIEVAL_SOURCES = ("bm25", "tfidf", "cosine", "userknn", "rp3beta", "p3alpha", "ease")
LEGACY_WEIGHT = 1.4


def load_pool_inputs(db, project, hours, out, include_baseline=True):
    cutoff = hours * HOUR
    db.read_parquet(str(out / f"requests_{hours}.parquet")).create_view("requests")
    if include_baseline:
        db.read_parquet(str(out / f"baseline_{hours}.parquet")).create_view("baseline")
    db.execute("""
        CREATE TEMP TABLE request_groups AS SELECT DISTINCT microcat_id,region_id FROM requests;
        CREATE TEMP VIEW active_requests AS SELECT * FROM requests;
    """)
    if hours:
        db.execute("""
            CREATE TEMP TABLE possible_items AS
            SELECT DISTINCT item_id FROM history SEMI JOIN request_groups USING (microcat_id,region_id)
            WHERE event_time_offset_us <= $1
        """, [cutoff])
        db.execute("""
            CREATE TEMP TABLE items AS
            WITH last_metadata AS (
                SELECT item_id,
                       arg_max(struct_pack(mc := microcat_id, rg := region_id, loc := location_id),
                               struct_pack(t := event_time_offset_us,
                                           mc := microcat_id, rg := region_id, loc := location_id)) AS meta
                FROM history SEMI JOIN possible_items USING (item_id)
                WHERE event_time_offset_us <= $1
                GROUP BY item_id
            )
            SELECT m.item_id, m.meta.mc AS microcat_id, m.meta.rg AS region_id, m.meta.loc AS location_id
            FROM last_metadata m
            SEMI JOIN request_groups g ON g.microcat_id=m.meta.mc AND g.region_id=m.meta.rg
        """, [cutoff])
        db.execute("DROP TABLE possible_items")
    else:
        db.execute("""
            CREATE TEMP VIEW items AS SELECT item_id,microcat_id,region_id,location_id
            FROM catalog SEMI JOIN request_groups USING (microcat_id,region_id)
        """)
    contacts = out / f"contacts_{hours}.parquet"
    if contacts.is_file():
        db.read_parquet(str(contacts)).create_view("contacts")
    else:
        project.prepare_contacts(db, cutoff)


def prepare_support(db, cutoff):
    """Compute full source support; truncation applies only to nomination."""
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


def baseline_from_support(db, project, hours, out):
    """Use the original serving query with the untruncated source tables."""
    project.prepare_fallback(db)
    context = """
        i.location_id,coalesce(c.daily_views,0) AS daily_views,
        coalesce(c.daily_messages,0) AS daily_messages,c.last_event_age_hours
    """
    for name, query in (
        ("popular", "SELECT p.* EXCLUDE (location_id,popular_rank),p.popular_rank AS rank,{context} "
                    "FROM item_popularity p JOIN items i USING (item_id) "
                    "LEFT JOIN item_context_full c USING (item_id) WHERE p.popular_rank<=150"),
        ("long_items", "SELECT p.user_id,p.microcat_id,p.region_id,p.item_id,"
                       "p.personal_rank AS rank,p.personal_views AS views,p.personal_favorite AS favorite,"
                       "p.age_hours,{context} FROM personal_support p JOIN items i USING (item_id) "
                       "LEFT JOIN item_context_full c USING (item_id) WHERE p.personal_rank<=80"),
        ("neighbors", "SELECT n.anchor_item_id,n.microcat_id,n.region_id,n.item_id,"
                      "n.neighbor_rank AS rank,n.pair_weight AS weight,coalesce(c.destination_views,0) AS views,"
                      "{context} FROM neighbor_support n JOIN items i USING (item_id) "
                      "LEFT JOIN item_context_full c USING (item_id) WHERE n.neighbor_rank<=60"),
    ):
        db.execute(f"CREATE OR REPLACE TEMP VIEW {name} AS " + query.format(context=context))
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE fallback AS
        SELECT f.*, {context}
        FROM fallback f JOIN items i USING (item_id) LEFT JOIN item_context_full c USING (item_id)
    """)
    save_baseline(db, project, hours, out)



def retrieval_input(db, source_path, materialize):
    if source_path is not None and source_path.is_file():
        if materialize:
            db.execute("""
                CREATE OR REPLACE TEMP TABLE retrieval_sources AS
                SELECT request_id,item_id,source,score,source_rank FROM read_parquet(?)
            """, [str(source_path)])
        else:
            db.read_parquet(str(source_path)).create_view("retrieval_sources", replace=True)
    else:
        db.execute("""
            CREATE OR REPLACE TEMP VIEW retrieval_sources AS
            SELECT 0::BIGINT request_id,0::INT item_id,'' source,0::FLOAT score,0::INT source_rank
            WHERE false
        """)


def assemble_pool(db, source_path, retrieval_weights, legacy_path=None, reuse_sources=False):
    names = {name: 0.35 for name in RETRIEVAL_SOURCES} | retrieval_weights
    if legacy_path is not None:
        names["legacy_wide"] = LEGACY_WEIGHT
    if not reuse_sources:
        retrieval_input(db, source_path, materialize=False)
    if legacy_path is not None:
        db.read_parquet(str(legacy_path)).create_view("legacy_rankings")
        db.execute("""
            CREATE OR REPLACE TEMP VIEW retrieval AS
            SELECT request_id,item_id,source,score,source_rank FROM retrieval_sources
            UNION ALL
            SELECT request_id,item_id,'legacy_wide',1.0/(60+position),position
            FROM legacy_rankings WHERE position<=200
        """)
    else:
        db.execute("CREATE OR REPLACE TEMP VIEW retrieval AS FROM retrieval_sources")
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


def expand(db, project, hours, out, legacy_path=None, require_retrieval=False,
           only_legacy=False, targets=True, wait_retrieval=0, deferred_legacy=None):
    import enrich

    elapsed = perf_counter()
    cutoff = hours * HOUR
    load_pool_inputs(db, project, hours, out)
    print(f"{hours} metadata, requests and contacts · {perf_counter()-elapsed:.1f}s", flush=True)
    prepare_support(db, cutoff)
    print(f"{hours} full original source support · {perf_counter()-elapsed:.1f}s", flush=True)
    source_path = out / f"retrieval_{hours}.parquet"
    wait_end = perf_counter() + wait_retrieval
    while not source_path.is_file() and perf_counter() < wait_end:
        sleep(2)
    use_retrieval = source_path.is_file()
    if require_retrieval and not use_retrieval:
        raise FileNotFoundError(source_path)
    retrieval_input(db, source_path if use_retrieval else None, materialize=True)
    source_counts = None
    for variant in ("expanded", "expanded_legacy"):
        path = None
        if variant == "expanded_legacy":
            path = legacy_path
            if path is None and deferred_legacy is not None and deferred_legacy.is_file():
                path = deferred_legacy
        if (variant == "expanded_legacy" and path is None) or (only_legacy and path is None):
            continue
        if variant == "expanded_legacy" and not only_legacy:
            for table in ("item_stats", "interests", "groups", "location_views",
                          "favorite_locations", "enrichment_anchors", "anchor_contacts"):
                db.execute(f"DROP TABLE {table}")
        assemble_pool(db, None, {}, path, reuse_sources=True)
        counts = dict(db.execute("""
            SELECT source,count(*) FROM graph_sources WHERE source <> 'legacy_wide' GROUP BY source
        """).fetchall())
        if require_retrieval and not counts:
            raise ValueError(f"No valid retrieval candidates for {variant} at {hours}h")
        if source_counts is not None and counts != source_counts:
            raise ValueError(f"Retrieval input changed between the two variants at {hours}h")
        source_counts = counts
        print(f"{hours} {variant} eligible nominees by retrieval source {dict(sorted(counts.items()))}",
              flush=True)
        enrich.prepare_features(db, cutoff)
        labels = out / f"labels_{hours}.parquet"
        query = enrich.enriched_query()
        if targets and labels.is_file():
            db.read_parquet(str(labels)).create_view("public_labels", replace=True)
            query = f"""SELECT p.*,(l.item_id IS NOT NULL)::UTINYINT AS target
                        FROM ({query}) p LEFT JOIN public_labels l USING (request_id,item_id)"""
        copy(db, f"SELECT * FROM ({query}) ORDER BY request_id,position",
             out / f"{variant}_{hours}.parquet", (cutoff, HOUR))
        print(f"{hours} {variant} pool ready · {perf_counter()-elapsed:.1f}s"
              f" · retrieval {'loaded' if use_retrieval else 'absent'}", flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--hours", required=True, type=int)
    parser.add_argument("--out", default=Path("slices"), type=Path)
    parser.add_argument("--sealed", default=Path("sealed"), type=Path)
    parser.add_argument("--stage", choices=("control", "control-requests", "baseline", "expand"), required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--memory", default="2GB")
    parser.add_argument("--spill", default="1GB")
    parser.add_argument("--legacy", type=Path)
    parser.add_argument("--deferred-legacy", type=Path)
    parser.add_argument("--require-retrieval", action="store_true")
    parser.add_argument("--wait-retrieval", type=int, default=0)
    parser.add_argument("--only-legacy", action="store_true")
    parser.add_argument("--no-targets", action="store_true")
    args = parser.parse_args()
    if args.only_legacy and not args.legacy:
        parser.error("--only-legacy requires --legacy")
    args.out.mkdir(parents=True, exist_ok=True)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.project.resolve() / "src"))
    import main as project
    data = args.data or args.project / "public_dataset"
    with project.connect(data, args.out / ".scratch" / f"{args.stage}_{args.hours}") as db:
        db.execute("SET threads=?", [args.threads])
        db.execute("SET memory_limit=?", [args.memory])
        db.execute("SET max_temp_directory_size=?", [args.spill])
        db.execute("SET preserve_insertion_order=false")
        db.execute("SET enable_progress_bar=false")
        if args.stage in ("control", "control-requests"):
            if args.hours != -60:
                parser.error("control uses the fixed -60 hour cutoff")
            control_requests(db, project, args.hours, args.out, args.sealed)
            if args.stage == "control":
                control_baseline(db, project, args.hours, args.out)
        elif args.stage == "baseline":
            load_pool_inputs(db, project, args.hours, args.out, include_baseline=False)
            prepare_support(db, args.hours * HOUR)
            baseline_from_support(db, project, args.hours, args.out)
        else:
            expand(db, project, args.hours, args.out, args.legacy,
                   args.require_retrieval, args.only_legacy, not args.no_targets,
                   args.wait_retrieval, args.deferred_legacy)


if __name__ == "__main__":
    main()
