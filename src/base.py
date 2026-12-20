import csv
import gzip
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier

import main

DATA = Path("public_dataset")
WORK = Path("work/models")
COLUMNS = ", ".join(f"a.{name}::FLOAT AS {name}" for name in main.FEATURES + main.CONTEXT_FEATURES)


def batches(hour):
    cutoff = hour * main.HOUR
    with main.connect(DATA, WORK / "cat_tmp") as db:
        main.prepare_snapshot(db, DATA, cutoff)
        main.prepare_contacts(db, cutoff)
        if hour:
            main.prepare_labels(db, cutoff)
        else:
            db.execute("CREATE TEMP VIEW active_requests AS FROM requests")
        total = main.prepare_batches(db, cutoff)
        for start in range(0, total, main.BATCH_SIZE):
            main.set_batch(db, start)
            main.rank_batch(db, 100)
            yield db
            print(f"{hour} ч · {min(start + main.BATCH_SIZE, total)}/{total}", flush=True)


def fit():
    xs, ys = [], []
    for db in batches(-72):
        rows = db.execute(f"""
            SELECT {COLUMNS}, (l.item_id IS NOT NULL)::UTINYINT AS target
            FROM ranked a LEFT JOIN labels l USING (request_id, item_id)
            ORDER BY a.request_id, a.position
        """).df()
        ys.append(rows.pop("target").to_numpy())
        xs.append(rows.to_numpy())
    model = CatBoostClassifier(iterations=140, depth=6, learning_rate=.1, random_seed=42,
                               thread_count=4, allow_writing_files=False, verbose=False)
    model.fit(np.concatenate(xs), np.concatenate(ys))
    model.save_model(str(WORK / "base.cbm"))
    return model


def export(model):
    with gzip.open(WORK / "catboost.csv.gz", "wt", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["request_id", "item_ids"])
        for db in batches(0):
            rows = db.execute(f"""
                SELECT request_id, item_id, {COLUMNS} FROM ranked a ORDER BY request_id, position
            """).df()
            x = rows.iloc[:, 2:].to_numpy()
            scores = model.predict(x, prediction_type="RawFormulaVal", thread_count=4)
            ranked_batch = rows[["request_id", "item_id", "position"]].assign(score=scores)
            writer.writerows(db.execute("""
                WITH top_items AS (
                    SELECT * FROM ranked_batch
                    QUALIFY row_number() OVER (PARTITION BY request_id ORDER BY score DESC, position) <= 10
                )
                SELECT b.request_id, coalesce(string_agg(t.item_id::VARCHAR, ' ' ORDER BY t.score DESC, t.position), '')
                FROM batch b LEFT JOIN top_items t USING (request_id)
                GROUP BY b.request_id ORDER BY b.request_id
            """).fetchall())


if __name__ == "__main__":
    export(fit())
