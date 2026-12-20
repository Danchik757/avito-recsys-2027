import argparse
import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb


ANSWER_SHA256 = "0a89b91c10a917bef2cd27615427c31ed5550a1d6746bd0e41a5ed55eb4f800f"
HEADER = ("request_id", "item_ids")


def request_ids(path):
    with duckdb.connect() as db:
        ids = db.execute("SELECT request_id FROM read_parquet(?)", [str(path)]).fetchall()
    required = {request[0] for request in ids}
    if len(required) != len(ids) or None in required:
        raise ValueError(f"{path}: некорректные идентификаторы запросов")
    return required


def extract(extra_path, requests_path, output_path, expected_sha256):
    required = request_ids(requests_path)
    if extra_path.resolve() == output_path.resolve():
        raise ValueError("Для малого CSV нужен отдельный путь")

    selected = {}
    with extra_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if tuple(next(reader, ())) != HEADER:
            raise ValueError(f"{extra_path}: неверный заголовок")
        for number, row in enumerate(reader, 2):
            if len(row) != 2:
                raise ValueError(f"{extra_path}:{number}: ожидаются две колонки")
            request_id, item_ids = row
            if request_id in required:
                if request_id in selected:
                    raise ValueError(f"{extra_path}: повтор запроса {request_id}")
                selected[request_id] = item_ids
    missing = required - selected.keys()
    if missing:
        raise ValueError(f"{extra_path}: отсутствуют {len(missing):,} малых запросов")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent) as temporary:
        path = Path(temporary) / output_path.name
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(HEADER)
            writer.writerows((request_id, selected[request_id]) for request_id in sorted(required))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if path.stat().st_size > 5_000_000:
            raise ValueError("answer.csv превышает 5 МБ")
        if digest != expected_sha256:
            raise ValueError(f"SHA-256 {digest}, ожидался {expected_sha256}")
        path.replace(output_path)
    print(f"{output_path} · {len(required):,} запросов · SHA-256 {digest}")


def main():
    parser = argparse.ArgumentParser(description="Извлечение малого ответа из полного CSV")
    parser.add_argument("--extra", type=Path, default=Path("answer_extra.csv"))
    parser.add_argument("--requests", type=Path, default=Path("public_dataset/requests.parquet"))
    parser.add_argument("--output", type=Path, default=Path("output/answer.csv"))
    args = parser.parse_args()
    extract(args.extra, args.requests, args.output, ANSWER_SHA256)


if __name__ == "__main__":
    main()
