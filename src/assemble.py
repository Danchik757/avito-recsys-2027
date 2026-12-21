import csv
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory

MODELS = Path(__file__).resolve().parents[1] / "models"
HEADER = ["request_id", "item_ids"]


def read_rows(stream):
    rows = csv.reader(stream)
    if next(rows) != HEADER:
        raise ValueError("неверный заголовок")
    return rows


def assemble(out=Path("output")):
    with gzip.open(MODELS / "request_ids.txt.gz", "rt", encoding="utf-8") as f:
        ids = set(f.read().splitlines())
    with gzip.open(MODELS / "lightgbm.csv.gz", "rt", encoding="utf-8", newline="") as f:
        changes = dict(read_rows(f))
    if not changes.keys() <= ids:
        raise ValueError("лишние прогнозы")

    out.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out) as directory:
        small = Path(directory) / "answer.csv"
        extra = Path(directory) / "answer_extra.csv"
        with (
            gzip.open(MODELS / "catboost.csv.gz", "rt", encoding="utf-8", newline="") as base,
            small.open("w", encoding="utf-8", newline="") as a,
            extra.open("w", encoding="utf-8", newline="") as b,
        ):
            short = csv.writer(a, lineterminator="\n")
            full = csv.writer(b, lineterminator="\n")
            short.writerow(HEADER)
            full.writerow(HEADER)
            for key, items in read_rows(base):
                row = key, changes.pop(key, items)
                full.writerow(row)
                if key in ids:
                    short.writerow(row)
                    ids.remove(key)

        if ids or changes:
            raise ValueError("пропущены запросы")
        for path in (small, extra):
            path.replace(out / path.name)


if __name__ == "__main__":
    assemble()
