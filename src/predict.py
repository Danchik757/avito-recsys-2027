import csv
import gzip
import sys
from pathlib import Path

import duckdb

from train import WORK, load_models, rank, read_rows


def predict(root, models):
    ids = dict(duckdb.execute("SELECT request_id, external_id FROM read_parquet(?)",
                              [str(root / "ids.parquet")]).fetchall())
    result = {}
    for start in range(0, max(ids), 500):
        rows = read_rows(root, 0, start, start + 500)
        if rows.empty:
            continue
        top = rank(rows, models).groupby("request_id").head(10)
        for key, group in top.groupby("request_id"):
            result[ids[key]] = " ".join(map(str, group.item_id))
    if result.keys() != set(ids.values()):
        raise ValueError("пропущены запросы")
    return result


def save(predictions, out, folder=WORK / "models", data=Path("public_dataset")):
    ids = set(duckdb.read_parquet(str(data / "requests.parquet")).df().request_id)
    if not predictions.keys() <= ids:
        raise ValueError("лишние запросы")
    out.mkdir(exist_ok=True, parents=True)
    with (gzip.open(folder / "catboost.csv.gz", "rt") as base,
          (out / "answer.csv").open("w", newline="") as small,
          (out / "answer_extra.csv").open("w", newline="") as extra):
        reader = csv.reader(base)
        header = next(reader)
        a, b = [csv.writer(f, lineterminator="\n") for f in (small, extra)]
        a.writerow(header)
        b.writerow(header)
        for key, original in reader:
            row = (key, predictions.get(key, original))
            b.writerow(row)
            if key in ids:
                a.writerow(row)
                ids.remove(key)
    if ids:
        raise ValueError("не все запросы в базе")


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else WORK / "models"
    save(predict(WORK, load_models(folder)), Path("output"), folder)
