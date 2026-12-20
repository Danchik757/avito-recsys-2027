import argparse
import csv
import hashlib
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import duckdb


ROOT = Path(__file__).resolve().parents[1]
HEADER = ("request_id", "item_ids")
INPUT = Path(__file__).with_name("scored_augmented-optuna__augmented-lgb200-full.csv")
FALLBACK = "51f010b:answer_extra.csv"
FALLBACK_SHA = "21d0836a09558f66989be679416350bddeddda459c1e848d1fe177e95636f23e"
INPUT_SHA = "ef03012e93cc3ca94874ba185d019132dd583d609c62d2c9896d5955b3f1634c"
EXPECTED = {
    "answer.csv": "2805224d572bb0f8a78fb6fa6db7b00cb194b24b3176113cb93877be5a9fba51",
    "answer_extra.csv": "3b7d7019385d6a4eaa790fb706c1eee4a2913011fa8640f787c177bb1250880b",
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_overrides():
    if sha256(INPUT) != INPUT_SHA:
        raise ValueError(f"{INPUT.name}: неверная SHA-256")
    with INPUT.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if tuple(next(reader)) != HEADER:
            raise ValueError(f"{INPUT.name}: неверный заголовок")
        result = {}
        for key, items in reader:
            if key in result:
                raise ValueError(f"Повтор запроса в ансамбле: {key}")
            result[key] = items
    return result


def hashed_lines(stream, digest):
    for line in stream:
        digest.update(line)
        yield line.decode("utf-8")


def replay(data, output):
    overrides = read_overrides()
    with duckdb.connect() as db:
        small = {row[0] for row in db.execute(
            "SELECT request_id FROM read_parquet(?)", [str(data / "requests.parquet")]
        ).fetchall()}
    if not overrides.keys() <= small:
        raise ValueError("Предикты ансамбля содержат запросы вне requests.parquet")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        stage = Path(temporary)
        digest = hashlib.sha256()
        with (
            subprocess.Popen(["git", "show", FALLBACK], cwd=ROOT, stdout=subprocess.PIPE) as git,
            git.stdout,
            (stage / "answer.csv").open("w", encoding="utf-8", newline="") as small_file,
            (stage / "answer_extra.csv").open("w", encoding="utf-8", newline="") as extra_file,
        ):
            reader = csv.reader(hashed_lines(git.stdout, digest), strict=True)
            if tuple(next(reader, ())) != HEADER:
                raise ValueError(f"{FALLBACK}: неверный заголовок")
            small_writer = csv.writer(small_file, lineterminator="\n")
            extra_writer = csv.writer(extra_file, lineterminator="\n")
            small_writer.writerow(HEADER)
            extra_writer.writerow(HEADER)
            for key, items in reader:
                row = key, overrides.get(key, items)
                extra_writer.writerow(row)
                if key in small:
                    small_writer.writerow(row)
        if git.returncode != 0:
            raise RuntimeError(f"git show завершился с кодом {git.returncode}")
        if digest.hexdigest() != FALLBACK_SHA:
            raise ValueError(f"{FALLBACK}: неверная SHA-256")
        for name, expected in EXPECTED.items():
            if sha256(stage / name) != expected:
                raise ValueError(f"{name}: восстановленный файл не совпадает с финальной выгрузкой")
        for name, expected in EXPECTED.items():
            (stage / name).replace(output / name)
            print(f"{expected}  {output / name}")


def main():
    parser = argparse.ArgumentParser(description="Воспроизведение финальной пары CSV")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "public_dataset")
    parser.add_argument("--out", type=Path, default=ROOT / "ensemble" / "replayed")
    args = parser.parse_args()
    replay(args.data_dir, args.out)


if __name__ == "__main__":
    main()
