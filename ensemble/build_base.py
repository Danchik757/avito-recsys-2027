import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from enrich import enriched_query, prepare_features
from main import (HOUR, connect, prepare_candidates, prepare_contacts, prepare_fallback,
                  prepare_item_context, prepare_snapshot, rank_batch)
from retrieve_new import merge_batch, prepare_graph, retrieve_batch
from server_export import parquet as write_parquet

GRAPH_POOLS = ("alt_rich",)


def prepare_export(db, data_dir, pool, cutoff=0, request_path=None, limit=None):
    prepare_snapshot(db, data_dir, cutoff)
    if request_path is not None:
        db.execute("""
            CREATE OR REPLACE TEMP TABLE requests AS
            SELECT r.* FROM requests r
            SEMI JOIN read_parquet($1) saved USING (request_id)
            ORDER BY request_id LIMIT coalesce($2, 9223372036854775807)
        """, [str(request_path), limit])
    # Внутренний номер сортируется один раз, внешние ID нужны только при записи CSV.
    db.execute("""
        CREATE TEMP TABLE request_ids AS
        SELECT request_id AS external_id,
               row_number() OVER (ORDER BY request_id)::INT AS request_id
        FROM requests
    """)
    db.execute("""
        CREATE OR REPLACE TEMP TABLE requests AS
        SELECT i.request_id, r.* EXCLUDE (request_id)
        FROM requests r JOIN request_ids i ON r.request_id = i.external_id
        ORDER BY i.request_id
    """)
    db.execute("CREATE TEMP VIEW active_requests AS SELECT * FROM requests")
    prepare_contacts(db, cutoff)
    prepare_candidates(db, cutoff, ("hybrid",))
    prepare_fallback(db)
    prepare_item_context(db, cutoff)
    started = perf_counter()
    prepare_features(db, cutoff, export=True)
    print(f"Расширенные признаки · {perf_counter() - started:.1f} с", flush=True)
    if pool in GRAPH_POOLS:
        started = perf_counter()
        prepare_graph(db, cutoff)
        print(f"Индекс графа · {perf_counter() - started:.1f} с", flush=True)
    return db.execute("SELECT count(*) FROM requests").fetchall()[0][0]


def build_pool(db, start, end, pool):
    db.execute("""
        CREATE OR REPLACE TEMP TABLE batch AS
        SELECT * FROM requests WHERE request_id > $1 AND request_id <= $2
    """, [start, end])
    rank_batch(db, "hybrid", 100, extended=True)
    db.execute("""
        CREATE OR REPLACE TEMP VIEW pool AS
        SELECT a.*, b.user_id, b.anchor_item_id, b.microcat_id, b.region_id
        FROM ranked a JOIN batch b USING (request_id)
    """)
    source = "pool"
    if pool in GRAPH_POOLS:
        retrieve_batch(db)
        merge_batch(db)
        source = "alternative"
    return enriched_query(source)


def configure(db):
    db.execute("SET memory_limit = '5GB'")
    db.execute("SET max_temp_directory_size = '3GB'")
    db.execute("SET preserve_insertion_order = false")


def base(data_dir, output_dir, batch_size):
    with TemporaryDirectory(dir=output_dir) as temporary:
        stage = Path(temporary)
        with connect(data_dir, stage / "scratch") as db:
            configure(db)
            total = prepare_export(db, data_dir, "alt_rich", request_path=data_dir / "requests.parquet")
            requests_count = db.execute("SELECT count(*) FROM read_parquet(?)", [
                str(data_dir / "requests.parquet")
            ]).fetchone()[0]
            if total != requests_count:
                raise ValueError(f"В полном списке найдено {total} из {requests_count} запросов")
            write_parquet(db, "SELECT *, 0::BIGINT AS n FROM requests", stage / "requests_0.parquet")
            write_parquet(db, "SELECT * FROM contacts", stage / "contacts_0.parquet")
            write_parquet(db, "SELECT * FROM request_ids", stage / "request_ids.parquet")
            write_parquet(db, """
                SELECT request_id, anchor_item_id AS item_id FROM requests WHERE false
            """, stage / "labels_0.parquet")
            parts = []
            for start in range(0, max(1, total), batch_size):
                end = min(start + batch_size, total)
                query = build_pool(db, start, end, "alt_rich")
                part = stage / f"part_{start:09d}.parquet"
                write_parquet(db, query, part, (0, HOUR))
                parts.append(str(part))
                print(f"Base {end:,}/{total:,}", flush=True)
            write_parquet(db, "SELECT * FROM read_parquet(?)", stage / "alt_rich_0.parquet", (parts,))
        for name in ("alt_rich_0", "requests_0", "contacts_0", "request_ids", "labels_0"):
            path = stage / f"{name}.parquet"
            path.replace(output_dir / path.name)



def main():
    parser = argparse.ArgumentParser(description="Сбор базовых кандидатов для официальных запросов")
    parser.add_argument("--data", type=Path, default=Path("public_dataset"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    base(args.data, args.out, args.batch_size)


if __name__ == "__main__":
    main()
