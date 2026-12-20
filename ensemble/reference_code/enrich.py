import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from main import HOUR, connect


FEATURES = {
    "item_views_7d": "i.views", "item_view_users_7d": "i.view_users",
    "item_favorite_users_7d": "i.favorite_users", "item_message_users_7d": "i.message_users",
    "item_message_rate": "(i.message_users+1.0)/(i.view_users+i.message_users+20)",
    "item_favorite_rate": "(i.favorite_users+1.0)/(i.view_users+i.favorite_users+20)",
    "item_views_6h": "i.views_6h", "item_messages_6h": "i.messages_6h",
    "item_first_age_hours": "($1-i.first_at)/$2", "item_last_age_hours": "($1-i.last_at)/$2",
    "item_view_acceleration": "(i.views_6h+1.0)/(i.views/28.0+1.0)",
    "item_message_age_hours": "($1-i.last_message_at)/$2",
    "interest_days": "coalesce(u.days,0)", "interest_span_hours": "(u.last_at-u.first_at)/$2",
    "favorite_age_hours": "($1-u.favorite_at)/$2",
    "personal_views_6h": "coalesce(u.views_6h,0)", "personal_views_24h": "coalesce(u.views_24h,0)",
    "anchor_since_interest_hours": "(a.last_view_at-u.last_at)/$2",
    "group_other_items": "coalesce(g.interest_items,0)-(u.days IS NOT NULL)::INT",
    "group_contact_items": "coalesce(g.contact_items,0)",
    "group_location_view_share": "coalesce(v.views,0)*1.0/nullif(g.views,0)",
    "group_favorite_location": "(i.location_id=m.location_id)::INT",
    "anchor_age_hours": "($1-a.last_view_at)/$2", "anchor_view_count": "coalesce(a.views,0)",
    "anchor_contacted": "(c.item_id IS NOT NULL)::INT", "query_personal_candidates": "p.personal_candidates",
    "candidate_sources": "(p.popular_rank IS NOT NULL)::INT+(p.personal_rank IS NOT NULL)::INT+(p.neighbor_rank IS NOT NULL)::INT",
}


def prepare_features(db, cutoff, export=False):
    item_scope = """
        SELECT item_id FROM items SEMI JOIN request_groups USING (microcat_id,region_id)
    """ if export else "SELECT DISTINCT item_id FROM pool"
    request_scope = "requests" if export else "pool"
    interest_scope = "" if export else """
        SEMI JOIN (SELECT DISTINCT user_id,item_id,microcat_id,region_id FROM pool) p
            USING (user_id,item_id,microcat_id,region_id)
    """
    db.execute(f"""
        CREATE TEMP TABLE item_stats AS
        SELECT h.item_id,
               count(*) FILTER (WHERE event_type='view') AS views,
               count(DISTINCT user_id) FILTER (WHERE event_type='view') AS view_users,
               count(DISTINCT user_id) FILTER (WHERE event_type='favorite') AS favorite_users,
               count(DISTINCT user_id) FILTER (WHERE event_type='first_text_message') AS message_users,
               count(*) FILTER (WHERE event_type='view' AND event_time_offset_us>$3) AS views_6h,
               count(*) FILTER (WHERE event_type='first_text_message' AND event_time_offset_us>$3) AS messages_6h,
               min(event_time_offset_us) AS first_at, max(event_time_offset_us) AS last_at,
               max(event_time_offset_us) FILTER (WHERE event_type='first_text_message') AS last_message_at,
               arg_max(struct_pack(loc:=location_id),
                       struct_pack(t:=event_time_offset_us,loc:=location_id)).loc AS location_id
        FROM history h SEMI JOIN ({item_scope}) p USING (item_id)
        WHERE event_time_offset_us>$1 AND event_time_offset_us<=$2
        GROUP BY h.item_id
    """, [cutoff-7*24*HOUR, cutoff, cutoff-6*HOUR])
    db.execute(f"""
        CREATE TEMP TABLE scoped_history AS
        SELECT h.user_id,h.item_id,h.microcat_id,h.region_id,h.location_id,h.event_type,
               h.event_time_offset_us AS t
        FROM history h
        SEMI JOIN (SELECT DISTINCT user_id,microcat_id,region_id FROM {request_scope}) p
            USING (user_id,microcat_id,region_id)
        WHERE event_time_offset_us>$1 AND event_time_offset_us<=$2
    """, [cutoff-18*24*HOUR, cutoff])
    db.execute(f"""
        CREATE TEMP TABLE interests AS
        SELECT h.user_id,h.item_id,h.microcat_id,h.region_id,
               count(DISTINCT floor(t/$1)) AS days, min(t) AS first_at, max(t) AS last_at,
               max(t) FILTER (WHERE event_type='favorite') AS favorite_at,
               count(*) FILTER (WHERE event_type='view' AND t>$2) AS views_6h,
               count(*) FILTER (WHERE event_type='view' AND t>$3) AS views_24h
        FROM scoped_history h
        {interest_scope}
        WHERE event_type IN ('view','favorite')
        GROUP BY h.user_id,h.item_id,h.microcat_id,h.region_id
    """, [24*HOUR, cutoff-6*HOUR, cutoff-24*HOUR])
    db.execute("""
        CREATE TEMP TABLE groups AS
        SELECT user_id,microcat_id,region_id,
               count(DISTINCT item_id) FILTER (WHERE event_type IN ('view','favorite')) AS interest_items,
               count(DISTINCT item_id) FILTER (WHERE event_type='first_text_message') AS contact_items,
               count(*) FILTER (WHERE event_type='view') AS views
        FROM scoped_history GROUP BY user_id,microcat_id,region_id
    """)
    db.execute("""
        CREATE TEMP TABLE location_views AS
        SELECT user_id,microcat_id,region_id,location_id,count(*) AS views
        FROM scoped_history WHERE event_type='view' AND location_id IS NOT NULL
        GROUP BY user_id,microcat_id,region_id,location_id
    """)
    db.execute("""
        CREATE TEMP TABLE favorite_locations AS
        SELECT * FROM location_views
        QUALIFY row_number() OVER (PARTITION BY user_id,microcat_id,region_id
                                  ORDER BY views DESC,location_id)=1
    """)
    db.execute(f"""
        CREATE TEMP TABLE enrichment_anchors AS
        SELECT h.user_id,h.item_id,h.microcat_id,h.region_id,max(t) AS last_view_at,count(*) AS views
        FROM scoped_history h SEMI JOIN (
            SELECT DISTINCT user_id,anchor_item_id AS item_id,microcat_id,region_id FROM {request_scope}
        ) p USING (user_id,item_id,microcat_id,region_id)
        WHERE event_type='view'
        GROUP BY h.user_id,h.item_id,h.microcat_id,h.region_id
    """)
    db.execute(f"""
        CREATE TEMP TABLE anchor_contacts AS
        SELECT DISTINCT h.user_id,h.item_id
        FROM history h SEMI JOIN (
            SELECT DISTINCT user_id,anchor_item_id AS item_id FROM {request_scope}
        ) p USING (user_id,item_id)
        WHERE event_type='first_text_message' AND event_time_offset_us<=$1
    """, [cutoff])
    db.execute("DROP TABLE scoped_history")


def enriched_query(source="pool"):
    feature_sql = ",\n".join(f"{formula} AS {name}" for name, formula in FEATURES.items())
    return f"""
            WITH candidates AS (
                SELECT *,count(personal_rank) OVER (PARTITION BY request_id) AS personal_candidates
                FROM {source}
            )
            SELECT p.* EXCLUDE (personal_candidates), {feature_sql}
            FROM candidates p
            LEFT JOIN item_stats i ON i.item_id=p.item_id
            LEFT JOIN interests u ON u.user_id=p.user_id AND u.item_id=p.item_id
                AND u.microcat_id=p.microcat_id AND u.region_id=p.region_id
            LEFT JOIN groups g ON g.user_id=p.user_id AND g.microcat_id=p.microcat_id AND g.region_id=p.region_id
            LEFT JOIN location_views v ON v.user_id=p.user_id AND v.microcat_id=p.microcat_id
                AND v.region_id=p.region_id AND v.location_id=i.location_id
            LEFT JOIN favorite_locations m ON m.user_id=p.user_id
                AND m.microcat_id=p.microcat_id AND m.region_id=p.region_id
            LEFT JOIN enrichment_anchors a ON a.user_id=p.user_id AND a.item_id=p.anchor_item_id
                AND a.microcat_id=p.microcat_id AND a.region_id=p.region_id
            LEFT JOIN anchor_contacts c ON c.user_id=p.user_id AND c.item_id=p.anchor_item_id
    """


def enrich(db, cutoff, output_path):
    prepare_features(db, cutoff)
    db.execute(f"""
        COPY ({enriched_query()}) TO $3 (FORMAT PARQUET, COMPRESSION ZSTD)
    """, [cutoff, HOUR, str(output_path)])


def main():
    parser = argparse.ArgumentParser(description="Дополнительные признаки кандидатов")
    parser.add_argument("--hours", type=int, required=True)
    parser.add_argument("--prefix", choices=("pool", "alt"), default="pool")
    parser.add_argument("--data-dir", type=Path, default=Path("../public_dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    if args.hours > 0:
        parser.error("--hours должен быть не больше 0")
    output_prefix = "rich" if args.prefix == "pool" else "alt_rich"
    source = args.output_dir / f"{args.prefix}_{args.hours}.parquet"
    destination = args.output_dir / f"{output_prefix}_{args.hours}.parquet"
    scratch = args.output_dir / ".scratch" / f"enrich_{args.prefix}_{args.hours}"
    with connect(args.data_dir, scratch) as db, TemporaryDirectory(dir=args.output_dir) as work_dir:
        db.read_parquet(str(source)).create_view("pool")
        partial = Path(work_dir) / destination.name
        enrich(db, args.hours * HOUR, partial)
        partial.replace(destination)
    feature_path = Path(__file__).with_name("extra.txt")
    feature_names = " ".join(FEATURES) + "\n"
    if not feature_path.is_file() or feature_path.read_text(encoding="utf-8") != feature_names:
        with TemporaryDirectory(dir=feature_path.parent) as work_dir:
            partial = Path(work_dir) / feature_path.name
            partial.write_text(feature_names, encoding="utf-8")
            partial.replace(feature_path)
    print(f"{destination} · {len(FEATURES)} признаков", flush=True)


if __name__ == "__main__":
    main()
