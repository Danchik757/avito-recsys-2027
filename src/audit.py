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
    small = read(folder / "answer.csv")
    extra = read(folder / "answer_extra.csv")
    if (folder / "answer.csv").stat().st_size > 5_000_000:
        raise ValueError("answer.csv больше 5 МБ")
    for rows, name in ((small, "requests"), (extra, "requests_extra")):
        expected = duckdb.execute("SELECT request_id FROM read_parquet(?)",
                                  [f"public_dataset/{name}.parquet"]).fetchall()
        if rows.keys() != {key for key, in expected}:
            raise ValueError(f"{name}: разные запросы")
    if any(extra.get(key) != items for key, items in small.items()):
        raise ValueError("ответы расходятся")


if __name__ == "__main__":
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("."))
    print("формат и запросы проверены")
