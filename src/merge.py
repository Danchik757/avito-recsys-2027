import argparse
import csv
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory

from extract import ANSWER_SHA256, HEADER, request_ids


def read_submitted(path, requests_path, expected_sha256):
    data = path.read_bytes()
    if len(data) > 5_000_000:
        raise ValueError(f"{path}: малый CSV превышает 5 МБ")
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"{path}: SHA-256 {digest}, ожидался {expected_sha256}")

    reader = csv.reader(io.StringIO(data.decode("utf-8"), newline=""), strict=True)
    if tuple(next(reader, ())) != HEADER:
        raise ValueError(f"{path}: неверный заголовок")
    result = {}
    previous = ""
    for number, row in enumerate(reader, 2):
        if len(row) != 2 or row[0] <= previous:
            raise ValueError(f"{path}:{number}: неверный формат или порядок request_id")
        previous, item_ids = row
        result[previous] = item_ids
    if result.keys() != request_ids(requests_path):
        raise ValueError(f"{path}: ID не совпадают с requests.parquet")
    return data, result


def merge_answers(extra_path, submitted_path, data_dir, output_dir, expected_sha256=ANSWER_SHA256):
    submitted_data, submitted = read_submitted(
        submitted_path, data_dir / "requests.parquet", expected_sha256
    )
    remaining = request_ids(data_dir / "requests_extra.parquet")
    if not submitted.keys() <= remaining:
        raise ValueError("Малые запросы отсутствуют в requests_extra.parquet")
    output_dir.mkdir(parents=True, exist_ok=True)
    changed = 0
    with TemporaryDirectory(dir=output_dir) as temporary:
        stage = Path(temporary)
        full = stage / "answer_extra.csv"
        small = stage / "answer.csv"
        with extra_path.open(encoding="utf-8", newline="") as source, full.open(
            "w", encoding="utf-8", newline=""
        ) as target:
            reader = csv.reader(source, strict=True)
            writer = csv.writer(target, lineterminator="\n")
            if tuple(next(reader, ())) != HEADER:
                raise ValueError(f"{extra_path}: неверный заголовок")
            writer.writerow(HEADER)
            previous = ""
            for number, row in enumerate(reader, 2):
                if len(row) != 2 or row[0] <= previous or row[0] not in remaining:
                    raise ValueError(f"{extra_path}:{number}: неверная строка или ID запроса")
                request_id, item_ids = row
                remaining.remove(request_id)
                previous = request_id
                official = submitted.get(request_id, item_ids)
                changed += official != item_ids
                writer.writerow((request_id, official))
        if remaining:
            raise ValueError(f"{extra_path}: не хватает {len(remaining):,} запросов")
        small.write_bytes(submitted_data)
        for path in (full, small):
            path.replace(output_dir / path.name)
    print(f"Заменено строк в полном CSV: {changed:,} из {len(submitted):,}", flush=True)
    return changed


def main():
    parser = argparse.ArgumentParser(description="Согласование полного CSV с отправленным малым ответом")
    parser.add_argument("--extra", type=Path, required=True)
    parser.add_argument("--submitted", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("public_dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    args = parser.parse_args()
    merge_answers(args.extra, args.submitted, args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
