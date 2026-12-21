import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

import main
from train import TRAIN, WORK

KEYS = {"request_id", "item_id", "user_id", "target", "n", "label", "labels", "id"}


def select_features(path):
    schema = duckdb.execute("DESCRIBE FROM read_parquet(?)", [str(path)]).fetchall()
    return [
        name for name, kind, *_ in schema
        if name not in KEYS and not name.endswith("_id")
        and (kind == "BOOLEAN" or any(t in kind for t in ("INT", "FLOAT", "DOUBLE", "DECIMAL")))
    ]


def select_categories(data):
    counts = {}
    for hour in TRAIN:
        with TemporaryDirectory() as tmp, main.connect(data, Path(tmp)) as db:
            cutoff = hour * main.HOUR
            main.prepare_snapshot(db, data, cutoff)
            main.prepare_contacts(db, cutoff)
            main.prepare_labels(db, cutoff)
            for category, count in db.execute("""
                SELECT microcat_id, count(*) FROM active_requests GROUP BY microcat_id
            """).fetchall():
                counts[category] = counts.get(category, 0) + count
    return sorted(counts, key=lambda category: (-counts[category], category))[:3]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="выбор входов для LightGBM")
    parser.add_argument("part", choices=["categories", "features"])
    parser.add_argument("--data", type=Path, default=Path("public_dataset"))
    parser.add_argument("--work", type=Path, default=WORK)
    args = parser.parse_args()
    selected = (select_categories(args.data) if args.part == "categories"
                else select_features(args.work / f"augmented_{TRAIN[0]}.parquet"))
    print(json.dumps(selected, indent=2))
