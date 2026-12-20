import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from collect import write_parquet
from enrich import enriched_query, prepare_features
from retrieve_new import merge_batch, prepare_graph, retrieve_batch
from main import (
    HOUR, connect, prepare_candidates, prepare_contacts, prepare_fallback,
    prepare_item_context, prepare_snapshot, rank_batch,
)


def prepare_export(db, data_dir, request_path):
    cutoff = 0
    prepare_snapshot(db, data_dir, cutoff)
    db.execute("""
        CREATE OR REPLACE TEMP TABLE requests AS
        SELECT r.* FROM requests r
        SEMI JOIN read_parquet($1) saved USING (request_id)
        ORDER BY request_id
    """, [str(request_path)])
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
    started = perf_counter()
    prepare_graph(db, cutoff)
    print(f"Индекс графа · {perf_counter() - started:.1f} с", flush=True)
    return db.execute("SELECT count(*) FROM requests").fetchall()[0][0]


def build_pool(db, start, end):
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
    retrieve_batch(db)
    merge_batch(db)
    return enriched_query("alternative")


def configure(db):
    db.execute("SET memory_limit = '5GB'")
    db.execute("SET max_temp_directory_size = '3GB'")
    db.execute("SET preserve_insertion_order = false")


def base(data_dir, output_dir, batch_size):
    with TemporaryDirectory(dir=output_dir) as temporary:
        stage = Path(temporary)
        with connect(data_dir, stage / "scratch") as db:
            configure(db)
            total = prepare_export(db, data_dir, request_path=data_dir / "requests.parquet")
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
                query = build_pool(db, start, end)
                part = stage / f"part_{start:09d}.parquet"
                write_parquet(db, query, part, (0, HOUR))
                parts.append(str(part))
                print(f"Base {end:,}/{total:,}", flush=True)
            write_parquet(db, "SELECT * FROM read_parquet(?)", stage / "alt_rich_0.parquet", (parts,))
        for name in ("alt_rich_0", "requests_0", "contacts_0", "request_ids", "labels_0"):
            path = stage / f"{name}.parquet"
            path.replace(output_dir / path.name)


def build_wide(data_dir, output_dir, num_parts):
    from wide import build_sources, fuse, prepare_location_sources, prepare_output, validate
    from wide_graph import build

    with TemporaryDirectory(dir=output_dir) as temporary:
        stage = Path(temporary)
        parts = []
        for index in range(num_parts):
            print(f"Wide · часть {index + 1}/{num_parts}", flush=True)
            with connect(data_dir, stage / f"scratch_{index}") as db:
                configure(db)
                prepare_snapshot(db, data_dir, 0)
                db.execute("""
                    CREATE OR REPLACE TEMP TABLE requests AS
                    SELECT * EXCLUDE (n) FROM read_parquet($1)
                    WHERE (request_id - 1) % $2 = $3
                """, [str(output_dir / "requests_0.parquet"), num_parts, index])
                if not db.execute("SELECT EXISTS (FROM requests)").fetchall()[0][0]:
                    continue
                db.execute("""
                    CREATE TEMP TABLE contacts AS
                    SELECT c.* FROM read_parquet($1) c SEMI JOIN requests r USING (user_id)
                """, [str(output_dir / "contacts_0.parquet")])
                db.execute("""
                    CREATE TEMP TABLE alt_rich AS
                    SELECT a.* FROM read_parquet($1) a SEMI JOIN requests r USING (request_id)
                """, [str(output_dir / "alt_rich_0.parquet")])
                db.execute("""
                    CREATE TEMP TABLE labels AS
                    SELECT request_id, anchor_item_id AS item_id FROM requests WHERE false
                """)
                build(db, 0)
                graph_columns = [row[0] for row in db.execute("DESCRIBE wide_graph").fetchall()]
                prepare_location_sources(db, 0)
                build_sources(db)
                fuse(db)
                db.execute("""
                    CREATE OR REPLACE TEMP TABLE wider AS
                    SELECT * FROM wider WHERE position <= 100
                """)
                validate(db)
                for table in ("source_rows", "group_items", "deficient", "fallback_page"):
                    db.execute(f"DROP TABLE IF EXISTS {table}")
                path = stage / f"wide_{index}.parquet"
                write_parquet(db, prepare_output(db, 0, graph_columns), path, (0, HOUR))
                parts.append(str(path))
        if not parts:
            raise ValueError("Нет запросов для построения широкого пула")
        destination = stage / "wider_0.parquet"
        with connect(data_dir, stage / "scratch_merge") as db:
            configure(db)
            write_parquet(db, "SELECT * FROM read_parquet(?)", destination, (parts,))
        destination.replace(output_dir / destination.name)


def predict(data_dir, output_dir, model_path, batch_size):
    import csv

    import numpy as np
    from catboost import CatBoost

    from wider import feature_sql

    model = CatBoost()
    model.load_model(str(model_path))
    names = tuple(model.feature_names_)
    quoted_features = feature_sql(names)
    source = output_dir / "wider_latent_0.parquet"
    with TemporaryDirectory(dir=output_dir) as temporary:
        stage = Path(temporary)
        path = stage / "answer.csv"
        with connect(data_dir, stage / "scratch") as db, path.open("w", encoding="utf-8", newline="") as stream:
            configure(db)
            db.read_parquet(str(output_dir / "request_ids.parquet")).create_view("request_ids")
            schema = {row[0] for row in db.execute("DESCRIBE FROM read_parquet(?)", [str(source)]).fetchall()}
            missing = set(names) - schema
            if missing:
                raise ValueError(f"В {source} отсутствуют признаки: {sorted(missing)}")
            total = db.execute("SELECT count(*) FROM request_ids").fetchone()[0]
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("request_id", "item_ids"))
            for start in range(0, total, batch_size):
                end = start + batch_size
                data = db.execute(f"""
                    SELECT request_id, item_id, position AS original_position, {quoted_features}
                    FROM read_parquet($1) WHERE request_id > $2 AND request_id <= $3 AND position <= 100
                    ORDER BY request_id, position, item_id
                """, [str(source), start, end]).fetchnumpy()
                request_ids = data["request_id"]
                result = {}
                if len(request_ids):
                    x = np.empty((len(request_ids), len(names)), dtype=np.float32)
                    for index, name in enumerate(names):
                        x[:, index] = np.ma.filled(data[name], np.nan)
                    scores = model.predict(x, prediction_type="RawFormulaVal", thread_count=4)
                    order = np.lexsort((data["item_id"], data["original_position"], -scores, request_ids))
                    sorted_requests = request_ids[order]
                    boundaries = np.flatnonzero(sorted_requests[1:] != sorted_requests[:-1]) + 1
                    for group in np.split(order, boundaries):
                        result[int(request_ids[group[0]])] = " ".join(
                            str(item) for item in data["item_id"][group[:10]]
                        )
                writer.writerows(
                    (external, result.get(key, ""))
                    for key, external in db.execute("""
                        SELECT request_id, external_id FROM request_ids
                        WHERE request_id > $1 AND request_id <= $2 ORDER BY request_id
                    """, [start, end]).fetchall()
                )
                print(f"Predict {min(end, total):,}/{total:,}", flush=True)
        if path.stat().st_size > 5_000_000:
            raise ValueError("answer.csv превышает 5 МБ")
        path.replace(output_dir / path.name)


def main():
    from latent import run as score_latent

    parser = argparse.ArgumentParser(description="Рекомендации для малого набора запросов")
    parser.add_argument("--data-dir", type=Path, default=Path("public_dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--batch-size", type=int, default=2_000)
    parser.add_argument("--parts", type=int, default=3)
    parser.add_argument("--model-path", type=Path, default=Path("model.cbm"))
    args = parser.parse_args()
    if args.batch_size <= 0 or args.parts <= 0:
        parser.error("--batch-size и --parts должны быть положительными")
    if not args.model_path.is_file():
        parser.error(f"Модель не найдена: {args.model_path}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base(args.data_dir, args.output_dir, args.batch_size)
    build_wide(args.data_dir, args.output_dir, args.parts)
    score_latent(0, args.data_dir, args.output_dir, join_wider=True)
    predict(args.data_dir, args.output_dir, args.model_path, args.batch_size)


if __name__ == "__main__":
    main()
