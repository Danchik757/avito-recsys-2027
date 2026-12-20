import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from main import (
    BATCH_SIZE, CONTEXT_FEATURES, FEATURES, HOUR, connect, prepare_batches,
    prepare_candidates, prepare_contacts, prepare_fallback, prepare_item_context,
    prepare_snapshot, rank_batch, set_batch,
)
from validation import prepare_labels


def write_parquet(db, query, path, params=()):
    db.execute(f"COPY ({query}) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [*params, str(path)])


def collect(hours, data_dir, output_dir):
    started = perf_counter()
    cutoff = hours * HOUR
    output_dir.mkdir(parents=True, exist_ok=True)
    scratch = output_dir / ".scratch" / str(hours)
    with connect(data_dir, scratch) as db, TemporaryDirectory(dir=scratch) as work_dir:
        prepare_snapshot(db, data_dir, cutoff)
        total = db.execute("SELECT count(*) FROM requests").fetchone()[0]
        print(f"T = {hours} ч · построено {total:,} запросов", flush=True)
        prepare_contacts(db, cutoff)
        prepare_labels(db, cutoff)
        positive = prepare_batches(db)
        print(f"С метками {positive:,} запросов", flush=True)

        write_parquet(db, """
            SELECT r.*, l.n
            FROM active_requests r JOIN label_counts l USING (request_id)
            ORDER BY request_id
        """, output_dir / f"requests_{hours}.parquet")
        write_parquet(db, "SELECT * FROM labels", output_dir / f"labels_{hours}.parquet")
        write_parquet(db, """
            SELECT c.* FROM contacts c SEMI JOIN active_requests r USING (user_id)
        """, output_dir / f"contacts_{hours}.parquet")

        prepare_candidates(db, cutoff, ("hybrid",))
        prepare_fallback(db)
        prepare_item_context(db, cutoff)
        feature_sql = ", ".join(f"a.{name}" for name in FEATURES if name != "position")
        feature_sql += ", " + ", ".join(f"a.{name}" for name in CONTEXT_FEATURES)
        parts = []
        for start in range(0, max(1, positive), BATCH_SIZE):
            set_batch(db, start)
            rank_batch(db, "hybrid", 100, extended=True)
            part = Path(work_dir) / f"{start:09d}.parquet"
            write_parquet(db, f"""
                SELECT b.request_id, b.user_id, b.anchor_item_id, b.microcat_id, b.region_id,
                       a.item_id, a.position, {feature_sql},
                       (l.item_id IS NOT NULL)::UTINYINT AS target, n.n
                FROM ranked a JOIN batch b USING (request_id)
                JOIN label_counts n USING (request_id)
                LEFT JOIN labels l USING (request_id, item_id)
                ORDER BY request_id, position
            """, part)
            parts.append(str(part))
            print(f"Кандидаты · {min(start + BATCH_SIZE, positive):,}/{positive:,}", flush=True)

        pool = output_dir / f"pool_{hours}.parquet"
        with TemporaryDirectory(dir=output_dir) as publish_dir:
            staged = Path(publish_dir) / pool.name
            write_parquet(db, "SELECT * FROM read_parquet(?)", staged, (parts,))
            staged.replace(pool)
        print(f"{pool} · {perf_counter() - started:.1f} с", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Сохранение исторических кандидатов hybrid")
    parser.add_argument("--hours", required=True, type=int)
    parser.add_argument("--data-dir", type=Path, default=Path("../public_dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    if args.hours > -24:
        parser.error("--hours должен быть не больше -24 для полного окна меток")
    collect(args.hours, args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
