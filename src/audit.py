import csv
import sys
from pathlib import Path

import duckdb


def read(path):
    rows = {}
    with path.open(newline="") as f:
        reader = csv.reader(f, strict=True)
        if next(reader) != ["request_id", "item_ids"]:
            raise ValueError(f"{path}: заголовок")
        prev = ""
        for key, text in reader:
            ids = list(map(int, text.split()))
            if key <= prev or len(ids) > 10 or len(ids) != len(set(ids)) or text != " ".join(map(str, ids)):
                raise ValueError(f"{path}: {key}")
            rows[key] = text
            prev = key
    return rows


def check(folder):
    with duckdb.connect(config={"threads": 4, "memory_limit": "4GB", "max_temp_directory_size": "0B"}) as db:
        for name in ("catalog", "history", "requests", "requests_extra"):
            db.read_parquet(f"public_dataset/{name}.parquet").create_view(name)
        for suffix in ("", "_extra"):
            name = f"answer{suffix}.csv"
            path = folder / name
            if not suffix and path.stat().st_size > 5_000_000:
                raise ValueError("answer.csv больше 5 МБ")
            rows = read(path)
            keys = db.execute(f"SELECT request_id FROM requests{suffix}").fetchall()
            if len(keys) != len(rows) or rows.keys() != {k for k, in keys}:
                raise ValueError(f"{name}: разные запросы")
            if not suffix:
                small = rows
            elif any(rows.get(k) != v for k, v in small.items()):
                raise ValueError("ответы расходятся")
            if path.resolve() != Path(name).resolve():
                original = read(Path(name))
                changed = sum(original.get(k) != v for k, v in rows.items())
                same = path.read_bytes() == Path(name).read_bytes()
                print(f"{name}: изменено {changed} из {len(rows)}, байты совпали: {same}")
                del original

        db.read_csv(str(path), columns={"request_id": "VARCHAR", "item_ids": "VARCHAR"},
                    header=True, delimiter=",").create_view("answers")
        db.execute("""
            CREATE TEMP TABLE recs AS
            SELECT r.*, c.microcat_id, c.region_id, string_split(a.item_ids, ' ')::BIGINT[] AS ids
            FROM requests_extra r JOIN answers a USING (request_id)
            LEFT JOIN catalog c ON c.item_id=r.anchor_item_id;
            CREATE TEMP VIEW contacts AS SELECT user_id,item_id FROM history
            WHERE event_type='first_text_message' AND event_time_offset_us<=0
        """)
        bad = db.execute("""
            WITH items AS (SELECT request_id, user_id, anchor_item_id, microcat_id, region_id, unnest(ids) AS item_id FROM recs)
            SELECT request_id FROM items i
            LEFT JOIN catalog c USING (item_id,microcat_id,region_id)
            LEFT JOIN contacts t ON t.user_id=i.user_id AND t.item_id=i.item_id
            WHERE c.item_id IS NULL OR i.item_id=i.anchor_item_id OR t.item_id IS NOT NULL LIMIT 1
        """).fetchone()
        if bad:
            raise ValueError(f"недопустимый кандидат: {bad[0]}")
        short = db.execute("""
            WITH short AS (SELECT * FROM recs WHERE coalesce(len(ids),0)<10)
            SELECT r.request_id FROM short r JOIN catalog c USING (microcat_id,region_id)
            ANTI JOIN contacts t ON t.user_id=r.user_id AND t.item_id=c.item_id
            WHERE c.item_id<>r.anchor_item_id
              AND NOT list_contains(coalesce(ids, []), c.item_id) LIMIT 1
        """).fetchone()
        if short:
            raise ValueError(f"неполная выдача: {short[0]}")


if __name__ == "__main__":
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("."))
    print("формат и кандидаты проверены")
