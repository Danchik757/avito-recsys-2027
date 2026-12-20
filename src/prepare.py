import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

import candidate_pool
import enrich
import latent
import main
import retrieval
import wide
from main import HOUR, write_parquet
from graph import prepare_graph, retrieve_batch, merge_batch

CATEGORIES = (1644658512, 1802861391, -1390038432)


def requests(db, data, root, hour):
    cutoff = hour * HOUR
    main.prepare_snapshot(db, data, cutoff)
    if hour == 0:
        db.execute(f"""
            CREATE OR REPLACE TEMP TABLE requests AS
            SELECT row_number() OVER (ORDER BY request_id) AS request_id,
                   request_id AS external_id, * EXCLUDE (request_id)
            FROM requests SEMI JOIN read_parquet(?) USING (request_id)
            WHERE microcat_id IN {CATEGORIES} AND region_id IS NOT NULL
        """, [str(data / "requests.parquet")])
        write_parquet(db, "SELECT request_id,external_id FROM requests", root / "ids.parquet")
        db.execute("ALTER TABLE requests DROP COLUMN external_id")
    else:
        db.execute(f"DELETE FROM requests WHERE microcat_id NOT IN {CATEGORIES}")
    main.prepare_contacts(db, cutoff)
    if hour:
        main.prepare_labels(db, cutoff)
    else:
        db.execute("CREATE TEMP VIEW active_requests AS FROM requests")
        db.execute("CREATE TEMP TABLE labels AS SELECT request_id, anchor_item_id AS item_id FROM requests WHERE false")
    write_parquet(db, "FROM active_requests ORDER BY request_id", root / f"requests_{hour}.parquet")
    for name in ("contacts", "labels"):
        write_parquet(db, f"FROM {name}", root / f"{name}_{hour}.parquet")


def candidates(db, root, hour, tmp):
    cutoff = hour * HOUR
    total = main.prepare_batches(db, cutoff)
    write_parquet(db, "FROM items SEMI JOIN request_groups USING (microcat_id,region_id)",
                  root / f"items_{hour}.parquet")
    enrich.prepare_features(db, cutoff, export=True)
    prepare_graph(db, cutoff)
    if not total:
        raise ValueError(f"нет запросов за {hour} ч")
    for start in range(0, total, main.BATCH_SIZE):
        main.set_batch(db, start)
        main.rank_batch(db, 100)
        db.execute("""
            CREATE OR REPLACE TEMP VIEW pool AS
            SELECT a.*, b.user_id, b.anchor_item_id, b.microcat_id, b.region_id
            FROM ranked a JOIN batch b USING (request_id)
        """)
        write_parquet(db, "FROM pool", tmp / f"baseline_{start}.parquet")
        retrieve_batch(db)
        merge_batch(db)
        write_parquet(db, enrich.enriched_query("alternative"), tmp / f"alt_rich_{start}.parquet", (cutoff, HOUR))
    for name in ("baseline", "alt_rich"):
        write_parquet(db, "FROM read_parquet(?)", root / f"{name}_{hour}.parquet",
                      [str(tmp / f"{name}_*.parquet")])


def prepare(hour, data=Path("public_dataset"), root=Path("work")):
    if hour != 0 and hour > -24:
        raise ValueError("нужны сутки для меток")
    root.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=root) as tmp, main.connect(data, Path(tmp) / "db") as db:
        requests(db, data, root, hour)
        candidates(db, root, hour, Path(tmp))
    retrieval.retrieve(data, root, hour)
    wide.run(hour, data, root)
    latent.run(hour, data, root)
    with main.connect(data, root / f"scratch_{hour}") as db:
        candidate_pool.expand(db, root, hour)


def use_snapshot(snapshot, root=Path("work")):
    snapshot = snapshot.resolve()
    manifest = json.loads(Path("models/snapshot.json").read_text())
    for name, expected in manifest.items():
        with (snapshot / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"{name}: другой снимок")

    root.mkdir(exist_ok=True, parents=True)
    links = [root / name for name in manifest if name != "ids.parquet"]
    ids = root / "ids.parquet"
    for path in [*links, ids]:
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    with duckdb.connect() as db:
        db.read_parquet(str(snapshot / "ids.parquet")).create_view("snapshot_ids")
        db.read_parquet(str(snapshot / "augmented_0.parquet")).create_view("snapshot_candidates")
        write_parquet(db, """
            SELECT request_id, external_id
            FROM snapshot_ids SEMI JOIN snapshot_candidates USING (request_id)
            ORDER BY request_id
        """, ids)
    for link in links:
        link.symlink_to(snapshot / link.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("hours", nargs="*", type=int)
    parser.add_argument("--snapshot", type=Path)
    args = parser.parse_args()
    if args.snapshot:
        if args.hours:
            parser.error("укажите снимок или часы")
        use_snapshot(args.snapshot)
    else:
        for hour in args.hours or [0]:
            prepare(hour)
