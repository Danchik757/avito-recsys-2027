import argparse
import csv
import hashlib
from pathlib import Path

import duckdb


def validate_format(path, limit=None):
    size = path.stat().st_size
    if limit is not None and size > limit:
        raise ValueError(f"{path}: {size:,} байт превышают лимит {limit:,}")
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file, strict=True)
        if next(reader, None) != ["request_id", "item_ids"]:
            raise ValueError(f"{path}: неверный заголовок")
        previous = ""
        count = short = 0
        for line, row in enumerate(reader, 2):
            if len(row) != 2 or row[0] <= previous:
                raise ValueError(f"{path}:{line}: неверный формат или порядок request_id")
            previous = row[0]
            items = tuple(map(int, row[1].split())) if row[1] else ()
            if (
                len(items) > 10 or len(items) != len(set(items))
                or row[1] != " ".join(map(str, items))
                or any(not -(2**63) <= item < 2**63 for item in items)
            ):
                raise ValueError(f"{path}:{line}: неверный список item_ids")
            count += 1
            short += len(items) < 10
    print(f"{path} · {size:,} байт · {count:,} строк · {short:,} коротких "
          f"· SHA-256 {digest.hexdigest()}", flush=True)
    return count


def read_answer(db, path, name):
    db.read_csv(
        str(path), header=True, delimiter=",", columns={"request_id": "VARCHAR", "item_ids": "VARCHAR"},
    ).create_view(name)


def fail_on_rows(db, sql, message):
    sample = db.execute(sql).fetchmany(5)
    if sample:
        raise ValueError(f"{message}: {sample}")


def validate(db, answer, requests, check_items=True):
    fail_on_rows(db, f"""
        SELECT coalesce(a.request_id, r.request_id) AS request_id
        FROM {answer} a FULL OUTER JOIN {requests} r USING (request_id)
        WHERE a.request_id IS NULL OR r.request_id IS NULL LIMIT 5
    """, f"{answer}: неполное совпадение ID")
    fail_on_rows(db, f"""
        SELECT request_id FROM {requests} GROUP BY request_id HAVING count(*) <> 1 LIMIT 5
    """, f"{requests}: повтор идентификаторов")
    if not check_items:
        return

    db.execute(f"""
        CREATE OR REPLACE TEMP VIEW audit_requests AS
        SELECT r.request_id, r.user_id, r.anchor_item_id, c.microcat_id, c.region_id
        FROM {requests} r LEFT JOIN catalog c ON c.item_id = r.anchor_item_id
    """)
    db.execute(f"""
        CREATE OR REPLACE TEMP VIEW audit_rows AS
        SELECT request_id, CASE WHEN coalesce(item_ids, '') = '' THEN []::BIGINT[]
                 ELSE string_split(item_ids, ' ')::BIGINT[] END AS items
        FROM {answer}
    """)
    db.execute("""
        CREATE OR REPLACE TEMP VIEW audit_items AS
        SELECT r.*, unnest(a.items) AS item_id FROM audit_rows a JOIN audit_requests r USING (request_id)
    """)
    fail_on_rows(db, """
        SELECT o.request_id, o.item_id
        FROM audit_items o LEFT JOIN catalog c USING (item_id)
        WHERE c.item_id IS NULL OR o.item_id = o.anchor_item_id
           OR c.microcat_id IS NULL OR c.region_id IS NULL
           OR c.microcat_id IS DISTINCT FROM o.microcat_id
           OR c.region_id IS DISTINCT FROM o.region_id LIMIT 5
    """, f"{answer}: кандидат вне каталога или группы, либо совпадает с anchor")
    fail_on_rows(db, """
        SELECT o.request_id, o.item_id
        FROM audit_items o SEMI JOIN history h ON h.user_id = o.user_id AND h.item_id = o.item_id
                          AND h.event_type = 'first_text_message' AND h.event_time_offset_us <= 0
        LIMIT 5
    """, f"{answer}: существующий контакт")
    fail_on_rows(db, """
        WITH short AS (
            SELECT r.*, len(a.items) AS item_count
            FROM audit_rows a JOIN audit_requests r USING (request_id)
            WHERE len(a.items) < 10
        ), alternatives AS (
            SELECT s.request_id, c.item_id
            FROM short s JOIN catalog c USING (microcat_id, region_id)
            ANTI JOIN history h ON h.user_id = s.user_id AND h.item_id = c.item_id
                             AND h.event_type = 'first_text_message' AND h.event_time_offset_us <= 0
            WHERE c.item_id <> s.anchor_item_id
        ), counts AS (
            SELECT request_id, count(DISTINCT item_id) AS available FROM alternatives GROUP BY request_id
        )
        SELECT request_id, item_count, coalesce(available, 0)
        FROM short LEFT JOIN counts USING (request_id)
        WHERE item_count <> least(10, coalesce(available, 0)) LIMIT 5
    """, f"{answer}: короткая строка при наличии кандидатов")


def main():
    parser = argparse.ArgumentParser(description="Аудит малого и дополнительного CSV")
    parser.add_argument("--small", required=True, type=Path)
    parser.add_argument("--extra", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("public_dataset"))
    args = parser.parse_args()
    validate_format(args.small, limit=5_000_000)
    if args.extra:
        validate_format(args.extra)
    if args.reference:
        validate_format(args.reference)
    with duckdb.connect(config={"threads": 3, "memory_limit": "4GB",
                                "max_temp_directory_size": "0B"}) as db:
        for name in ("catalog", "history", "requests", "requests_extra"):
            if name != "requests_extra" or args.extra:
                db.read_parquet(str(args.data_dir / f"{name}.parquet")).create_view(name)
        read_answer(db, args.small, "small_answer")
        if args.extra:
            read_answer(db, args.extra, "extra_answer")
            validate(db, "small_answer", "requests", check_items=False)
            fail_on_rows(db, """
                SELECT s.request_id FROM small_answer s LEFT JOIN extra_answer e USING (request_id)
                WHERE e.request_id IS NULL OR coalesce(s.item_ids, '') <> coalesce(e.item_ids, '') LIMIT 5
            """, "CSV расходятся на малых запросах")
            validate(db, "extra_answer", "requests_extra")
        else:
            validate(db, "small_answer", "requests")
        if args.reference:
            read_answer(db, args.reference, "reference_answer")
            validate(db, "reference_answer", "requests", check_items=False)
            total, changed, first = db.execute("""
                SELECT count(*), count(*) FILTER (WHERE coalesce(a.item_ids, '') <> coalesce(r.item_ids, '')),
                       count(*) FILTER (WHERE split_part(coalesce(a.item_ids, ''), ' ', 1)
                                            <> split_part(coalesce(r.item_ids, ''), ' ', 1))
                FROM small_answer a JOIN reference_answer r USING (request_id)
            """).fetchone()
            if total:
                print(f"Изменено выдач {changed:,}/{total:,} ({changed / total:.2%}), "
                      f"первых мест {first:,}/{total:,} ({first / total:.2%})")
    print("Аудит пройден")


if __name__ == "__main__":
    main()
