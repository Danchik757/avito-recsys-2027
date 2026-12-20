import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from collect import write_parquet
from enrich import FEATURES as EXTRA_FEATURES, enriched_query, prepare_features
from main import CONTEXT_FEATURES, FEATURES, HOUR, connect, prepare_snapshot


SOURCE_RANKS = ("alt_position", "multi_rank", "anchor_location_rank", "preferred_location_rank", "growth_rank", "group_rank")


def load_inputs(db, data_dir, root, hours):
    cutoff = hours * HOUR
    prepare_snapshot(db, data_dir, cutoff)
    db.execute("""
        CREATE OR REPLACE TEMP TABLE requests AS
        SELECT * EXCLUDE (n) FROM read_parquet($1)
    """, [str(root / f"requests_{hours}.parquet")])
    for name in ("contacts", "labels", "alt_rich"):
        db.read_parquet(str(root / f"{name}_{hours}.parquet")).create_view(name)


def prepare_location_sources(db, cutoff):
    db.execute("""
        CREATE TEMP TABLE activity AS
        SELECT item_id, count(*) FILTER (WHERE event_type='view' AND event_time_offset_us>$3) AS v6,
               count(*) FILTER (WHERE event_type='view') AS v24,
               count(*) FILTER (WHERE event_type='first_text_message' AND event_time_offset_us>$3) AS m6,
               count(*) FILTER (WHERE event_type='first_text_message') AS m24,
               count(*) FILTER (WHERE event_type='favorite') AS f24,
               ($2 - max(event_time_offset_us)) / $4 AS last_event_age_hours
        FROM history
        WHERE event_time_offset_us>$1 AND event_time_offset_us<=$2
        GROUP BY item_id
    """, [cutoff-24*HOUR, cutoff, cutoff-6*HOUR, HOUR])
    db.execute("""
        CREATE TEMP TABLE group_items AS
        SELECT i.item_id,i.microcat_id,i.region_id,i.location_id,
               row_number() OVER (PARTITION BY i.microcat_id,i.region_id
                   ORDER BY m24 DESC NULLS LAST,f24 DESC NULLS LAST,v24 DESC NULLS LAST,i.item_id) AS group_rank
        FROM items i SEMI JOIN (SELECT DISTINCT microcat_id,region_id FROM requests) r USING (microcat_id,region_id)
        LEFT JOIN activity a USING (item_id)
        ORDER BY group_rank
    """)
    db.execute("""
        CREATE TEMP TABLE location_items AS
        SELECT i.microcat_id,i.region_id,i.location_id,i.item_id,
               row_number() OVER (PARTITION BY i.microcat_id,i.region_id,i.location_id
                   ORDER BY m24 DESC,f24 DESC,v24 DESC,i.item_id) AS rank
        FROM activity JOIN items i USING (item_id)
        SEMI JOIN (SELECT DISTINCT microcat_id,region_id FROM requests) r USING (microcat_id,region_id)
        WHERE i.location_id IS NOT NULL
        QUALIFY rank<=120
    """)
    db.execute("""
        CREATE TEMP TABLE growth_items AS
        SELECT i.microcat_id,i.region_id,i.item_id,
               row_number() OVER (PARTITION BY i.microcat_id,i.region_id
                   ORDER BY (v6 + 4.0*m6) / sqrt(5 + v24 + 4.0*m24) DESC,i.item_id) AS growth_rank
        FROM activity JOIN items i USING (item_id)
        SEMI JOIN (SELECT DISTINCT microcat_id,region_id FROM requests) r USING (microcat_id,region_id)
        WHERE v6 + m6 > 0
        QUALIFY growth_rank<=150
    """)
    db.execute("""
        CREATE TEMP TABLE preferred_locations AS
        SELECT h.user_id,h.microcat_id,h.region_id,h.location_id,
               row_number() OVER (PARTITION BY h.user_id,h.microcat_id,h.region_id
                   ORDER BY count(*) DESC,max(event_time_offset_us) DESC,h.location_id) AS preference
        FROM history h
        SEMI JOIN (SELECT DISTINCT user_id,microcat_id,region_id FROM requests) r
            USING (user_id,microcat_id,region_id)
        WHERE event_type='view' AND h.location_id IS NOT NULL
          AND event_time_offset_us>$1 AND event_time_offset_us<=$2
        GROUP BY h.user_id,h.microcat_id,h.region_id,h.location_id
        QUALIFY preference<=3
    """, [cutoff-18*24*HOUR, cutoff])


def build_sources(db):
    db.execute("""
        CREATE TEMP TABLE source_rows AS
        WITH local AS (
            SELECT r.request_id,l.item_id,l.rank AS anchor_location_rank
            FROM requests r JOIN location_items l ON l.microcat_id=r.microcat_id
                AND l.region_id=r.region_id AND l.location_id=r.anchor_location_id
        ), preferred_items AS (
            SELECT r.request_id,l.item_id,min(120*(p.preference-1)+l.rank) AS ordinal
            FROM requests r JOIN preferred_locations p USING (user_id,microcat_id,region_id)
            JOIN location_items l USING (microcat_id,region_id,location_id)
            GROUP BY r.request_id,l.item_id
        ), preferred AS (
            SELECT request_id,item_id,row_number() OVER (
                PARTITION BY request_id ORDER BY ordinal,item_id) AS preferred_location_rank
            FROM preferred_items QUALIFY preferred_location_rank<=180
        ), sources AS (
            SELECT request_id,item_id,position AS alt_position,personal_rank IS NOT NULL AS personal FROM alt_rich
            UNION ALL BY NAME
            SELECT request_id,item_id,multi_rank FROM wide_graph WHERE multi_rank<=500
            UNION ALL BY NAME SELECT * FROM local
            UNION ALL BY NAME SELECT * FROM preferred
            UNION ALL BY NAME
            SELECT r.request_id,i.item_id,i.growth_rank FROM requests r
            JOIN growth_items i USING (microcat_id,region_id)
            UNION ALL BY NAME
            SELECT r.request_id,i.item_id,i.group_rank FROM requests r
            JOIN (SELECT * FROM group_items WHERE group_rank<=500) i USING (microcat_id,region_id)
        )
        SELECT s.* FROM sources s JOIN requests r USING (request_id)
        SEMI JOIN items i ON i.item_id=s.item_id AND i.microcat_id=r.microcat_id AND i.region_id=r.region_id
        ANTI JOIN contacts c ON c.user_id=r.user_id AND c.item_id=s.item_id
        WHERE s.item_id<>r.anchor_item_id
    """)
    for table in ("location_items", "growth_items", "preferred_locations"):
        db.execute(f"DROP TABLE {table}")


def fuse(db):
    ranks = ", ".join(f"max({rank}) AS {rank}" for rank in SOURCE_RANKS)
    weights = (2.0, 1.4, 1.0, 1.1, 0.9, 0.55)
    rrf = " + ".join(f"coalesce(round({weight * 1e8} / (60 + {rank}))::BIGINT, 0)"
                     for rank, weight in zip(SOURCE_RANKS, weights))
    db.execute(f"""
        CREATE TEMP TABLE wider AS
        WITH grouped AS (
            SELECT request_id,item_id,bool_or(personal) AS personal,{ranks}
            FROM source_rows GROUP BY request_id,item_id
        )
        SELECT request_id,item_id, {", ".join(SOURCE_RANKS)}, {rrf} AS wide_rrf_score,
               row_number() OVER (PARTITION BY request_id
                   ORDER BY CASE WHEN personal OR alt_position<=90 THEN 0 ELSE 1 END,
                            ({rrf}) DESC,item_id) AS position
        FROM grouped QUALIFY position<=500
    """)
    db.execute("""
        CREATE TEMP TABLE deficient AS
        SELECT r.*,coalesce(n,0) AS n
        FROM requests r LEFT JOIN (
            SELECT request_id,count(*) AS n FROM wider GROUP BY request_id
        ) a USING (request_id)
        WHERE coalesce(n,0)<500
    """)
    start = 500
    while db.execute("SELECT EXISTS (FROM deficient)").fetchone()[0]:
        db.execute("""
            CREATE OR REPLACE TEMP TABLE fallback_page AS
            SELECT i.* FROM group_items i SEMI JOIN deficient r USING (microcat_id,region_id)
            WHERE group_rank>$1 AND group_rank<=$2
        """, [start, start+500])
        if not db.execute("SELECT EXISTS (FROM fallback_page)").fetchone()[0]:
            break
        db.execute("""
            INSERT INTO wider (request_id,item_id,group_rank,wide_rrf_score,position)
            SELECT r.request_id,i.item_id,i.group_rank,0,
                   r.n+row_number() OVER (PARTITION BY r.request_id ORDER BY i.group_rank) AS position
            FROM deficient r JOIN fallback_page i USING (microcat_id,region_id)
            ANTI JOIN contacts c ON c.user_id=r.user_id AND c.item_id=i.item_id
            ANTI JOIN wider w ON w.request_id=r.request_id AND w.item_id=i.item_id
            WHERE i.item_id<>r.anchor_item_id QUALIFY position<=500
        """)
        start += 500
        db.execute("""
            CREATE OR REPLACE TEMP TABLE deficient AS
            SELECT r.* REPLACE (a.n AS n)
            FROM deficient r LEFT JOIN (SELECT request_id,count(*) AS n FROM wider GROUP BY request_id) a
                USING (request_id)
            SEMI JOIN (SELECT * FROM fallback_page WHERE group_rank=$1) p USING (microcat_id,region_id)
            WHERE coalesce(a.n,0)<500
        """, [start])


def report(db, name, candidates, unique=None):
    rows = db.execute(f"""
        WITH source AS ({candidates}), by_request AS (
            SELECT s.request_id,count(*) AS size,count(l.item_id) AS hits
            FROM source s LEFT JOIN labels l USING (request_id,item_id)
            GROUP BY s.request_id
        ), truth AS (SELECT request_id,count(*) AS n FROM labels GROUP BY request_id)
        SELECT avg(coalesce(hits,0)*1.0/n),avg((coalesce(hits,0)>0)::INT),
               avg((size IS NOT NULL)::INT),sum(coalesce(hits,0)),count(*)
        FROM truth LEFT JOIN by_request USING (request_id)
    """).fetchone()
    recall, hit, coverage, hits, total = rows
    if not total:
        return
    suffix = f" · уникальных попаданий {unique:,}" if unique is not None else ""
    print(f"{name} · Recall {recall:.6f} · Hit {hit:.6f} · покрытие {coverage:.6f}"
          f" · попаданий {hits:,} · N={total:,}{suffix}", flush=True)


def diagnostics(db, graph_columns):
    counts = "+".join(f"({rank} IS NOT NULL)::INT" for rank in SOURCE_RANKS)
    db.execute(f"""
        CREATE TEMP TABLE source_hits AS
        SELECT s.request_id,s.item_id,{", ".join(f"max({rank}) AS {rank}" for rank in SOURCE_RANKS)}
        FROM source_rows s SEMI JOIN labels l USING (request_id,item_id)
        GROUP BY s.request_id,s.item_id
    """)
    for rank in SOURCE_RANKS:
        unique = db.execute(f"""
            SELECT count(*) FROM source_hits WHERE ({counts})=1 AND {rank} IS NOT NULL
        """).fetchone()[0]
        report(db, rank, f"SELECT request_id,item_id FROM source_rows WHERE {rank} IS NOT NULL", unique)
    graph_ranks = [name for name in graph_columns if name.startswith("wide_rank_")]
    if graph_ranks:
        print("Графовые абляции @100 до ограничения общего пула", flush=True)
    for rank in graph_ranks:
        others = " AND ".join(f"coalesce({other}, 101)>100" for other in graph_ranks if other != rank) or "true"
        unique = db.execute(f"""
            SELECT count(*) FROM wide_graph SEMI JOIN labels USING (request_id,item_id)
            WHERE {rank}<=100 AND {others}
        """).fetchone()[0]
        report(db, rank, f"SELECT request_id,item_id FROM wide_graph WHERE {rank}<=100", unique)
    report(db, "Wider@500", "SELECT request_id,item_id FROM wider")


def validate(db):
    result = db.execute("""
        WITH checks AS (
            SELECT count(*) FILTER (WHERE i.item_id IS NULL OR w.item_id=r.anchor_item_id
                                           OR c.item_id IS NOT NULL) AS invalid
            FROM wider w JOIN requests r USING (request_id)
            LEFT JOIN items i ON i.item_id=w.item_id AND i.microcat_id=r.microcat_id AND i.region_id=r.region_id
            LEFT JOIN contacts c ON c.user_id=r.user_id AND c.item_id=w.item_id
        ), bad_order AS (
            SELECT request_id FROM wider GROUP BY request_id
            HAVING count(*)<>count(DISTINCT item_id) OR count(*)<>count(DISTINCT position)
                OR min(position)<>1 OR max(position)<>count(*) OR count(*)>500
        )
        SELECT invalid,(SELECT count(*) FROM bad_order) FROM checks
    """).fetchone()
    if any(result):
        raise ValueError(f"Недопустимые кандидаты или позиции: {result}")


def prepare_output(db, cutoff, graph_columns):
    db.execute("""
        CREATE TEMP VIEW pool AS
        SELECT w.*,r.user_id,r.anchor_item_id,r.microcat_id,r.region_id,
               a.popular_rank,a.personal_rank,a.neighbor_rank
        FROM wider w JOIN requests r USING (request_id)
        LEFT JOIN alt_rich a USING (request_id,item_id)
    """)
    prepare_features(db, cutoff)
    existing = {row[0] for row in db.execute("DESCRIBE alt_rich").fetchall()}
    reserved = {"request_id", "item_id", "position", "target", "n", "user_id",
                "anchor_item_id", "microcat_id", "region_id", "anchor_location_id", "location_id"}
    expected = (*FEATURES, *CONTEXT_FEATURES, *EXTRA_FEATURES, "old_rank", "graph_rank",
                "graph_score", "graph_users", "graph_seeds", "rrf_score")
    missing = (set(expected) - {"position"}) - existing
    if missing:
        raise ValueError(f"В alt_rich отсутствуют признаки: {sorted(missing)}")
    base = []
    contextual = {
        "same_location": "(r.anchor_location_id=i.location_id)::INT",
        "daily_views": "coalesce(t.v24,0)",
        "daily_messages": "coalesce(t.m24,0)",
        "last_event_age_hours": "t.last_event_age_hours",
    }
    for name in expected:
        if name == "position":
            continue
        if name in EXTRA_FEATURES:
            base.append(f"CASE WHEN a.item_id IS NULL THEN p.{name} ELSE a.{name} END AS {name}")
        elif name in contextual:
            base.append(f"CASE WHEN a.item_id IS NULL THEN {contextual[name]} ELSE a.{name} END AS {name}")
        else:
            base.append(f"a.{name}")
    graph = [f"g.{name}" for name in graph_columns if name not in reserved | set(SOURCE_RANKS)]
    ranks = [f"p.{name}" for name in (*SOURCE_RANKS, "wide_rrf_score")]
    return f"""
        SELECT p.request_id,p.item_id,p.position,(l.item_id IS NOT NULL)::UTINYINT AS target,
               {", ".join(base + ranks + graph)}
        FROM ({enriched_query()}) p
        LEFT JOIN alt_rich a USING (request_id,item_id)
        LEFT JOIN wide_graph g USING (request_id,item_id)
        LEFT JOIN labels l USING (request_id,item_id)
        LEFT JOIN activity t ON t.item_id=p.item_id
        LEFT JOIN items i ON i.item_id=p.item_id
        JOIN requests r ON r.request_id=p.request_id
    """


def run(hours, data_dir, root):
    from wide_graph import build

    cutoff = hours * HOUR
    started = perf_counter()
    destination = root / f"wider_{hours}.parquet"
    with TemporaryDirectory(dir=root) as temporary:
        stage = Path(temporary)
        with connect(data_dir, stage / "scratch") as db:
            db.execute("SET preserve_insertion_order = false")
            load_inputs(db,data_dir,root,hours)
            build(db,cutoff)
            graph_columns = [row[0] for row in db.execute("DESCRIBE wide_graph").fetchall()]
            prepare_location_sources(db,cutoff)
            build_sources(db)
            fuse(db)
            diagnostics(db,graph_columns)
            validate(db)
            db.execute("DROP TABLE source_rows")
            db.execute("DROP TABLE source_hits")
            db.execute("DROP TABLE group_items")
            query=prepare_output(db,cutoff,graph_columns)
            part=stage/destination.name
            write_parquet(db,query,part,(cutoff,HOUR))
            bad = db.execute("""
                SELECT count(*) FROM read_parquet($1) p LEFT JOIN labels l USING (request_id,item_id)
                WHERE p.target IS DISTINCT FROM (l.item_id IS NOT NULL)::UTINYINT
            """,[str(part)]).fetchone()[0]
            if bad:
                raise ValueError(f"Несовпадение target с labels у {bad} кандидатов")
        part.replace(destination)
    print(f"{destination} · {perf_counter()-started:.1f} с",flush=True)


def main():
    parser=argparse.ArgumentParser(description="Сбор расширенного пула до 500 объявлений")
    parser.add_argument("--hours",type=int,required=True)
    parser.add_argument("--data-dir",type=Path,default=Path("../public_dataset"))
    parser.add_argument("--output-dir",type=Path,default=Path("."))
    args=parser.parse_args()
    if args.hours > -24:
        parser.error("--hours должен быть не больше -24")
    run(args.hours, args.data_dir, args.output_dir)


if __name__=="__main__":
    main()
