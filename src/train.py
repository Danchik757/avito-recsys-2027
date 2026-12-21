import argparse
import json
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

MODELS = Path("models")
WORK = Path("work")
FEATURES = json.loads((MODELS / "features.json").read_text())
TRAIN = (-216, -192)
DEV = (-168, -144)
CONTROL = -60


def read_rows(root, hour, start=0, end=2**63 - 1, k=200):
    columns = ", ".join(f'p."{name}"::FLOAT AS "{name}"' for name in FEATURES)
    path = root / f"augmented_{hour}.parquet"
    return duckdb.execute(f"""
        SELECT request_id, item_id, position AS pos, {columns}
        FROM read_parquet(?) p
        WHERE position <= ? AND request_id > ? AND request_id <= ?
        ORDER BY request_id, position, item_id
    """, [str(path), k, start, end]).df()


def labeled(root, hour, k=200):
    rows = read_rows(root, hour, k=k)
    labels = duckdb.read_parquet(str(root / f"labels_{hour}.parquet")).df()
    keys = ["request_id", "item_id"]
    rows["hit"] = pd.MultiIndex.from_frame(rows[keys]).isin(pd.MultiIndex.from_frame(labels[keys]))
    return rows, labels.groupby("request_id").size()


def training_arrays(slices, k):
    parts, groups = [], []
    for rows, _ in slices:
        rows = rows[rows.pos <= k]
        counts = rows.groupby("request_id").hit.agg(["sum", "size"])
        mixed = counts[(counts["sum"] > 0) & (counts["sum"] < counts["size"])]
        parts.append(rows[rows.request_id.isin(mixed.index)])
        groups.extend(mixed["size"])
    data = pd.concat(parts, ignore_index=True)
    return data[FEATURES].to_numpy(), data.hit.to_numpy("uint8"), groups


def train(root=WORK):
    x, y, groups = training_arrays((labeled(root, h) for h in TRAIN), 200)
    xv, yv, valid_groups = training_arrays((labeled(root, h) for h in DEV), 200)
    output = root / "models"
    output.mkdir(exist_ok=True)
    params = {
        "base": dict(n_estimators=180, min_child_samples=40),
        "tuned": dict(n_estimators=190, min_child_samples=50, max_depth=5,
                      reg_lambda=1., colsample_bytree=.99),
    }
    for name, options in params.items():
        model = lgb.LGBMRanker(objective="lambdarank", learning_rate=.08, num_leaves=31,
                              random_state=42, n_jobs=4, force_col_wise=True, verbosity=-1,
                              lambdarank_truncation_level=13, **options)
        stop = 18 if name == "tuned" else 20
        model.fit(x, y, group=groups, eval_set=[(xv, yv)], eval_group=[valid_groups],
                  eval_at=[10], callbacks=[lgb.early_stopping(stop)])
        model.booster_.save_model(str(output / f"{name}.txt"))
    return output


def load_models(folder):
    return [lgb.Booster(model_file=str(folder / f"{name}.txt")) for name in ("tuned", "base")]


def rank(rows, models, weights=None):
    x = rows[FEATURES].to_numpy()
    scores = np.zeros(len(rows), dtype=np.float32)
    if weights is None:
        weights = (.75, .25) if len(models) == 2 else (1.,)
    for model, weight in zip(models, weights, strict=True):
        pred = pd.Series(model.predict(x, num_threads=4).astype("float32"), index=rows.index)
        groups = pred.groupby(rows.request_id)
        lo = groups.transform("min")
        span = groups.transform("max") - lo
        scaled = (pred - lo) / span.replace(0, np.nan)
        scores += weight * scaled.fillna(0).to_numpy()
    return rows.assign(score=scores).sort_values(
        ["request_id", "score", "pos", "item_id"], ascending=[True, False, True, True])


def evaluate(root, hour, models):
    rows, counts = labeled(root, hour)
    return metrics(rank(rows, models), counts)


def metrics(ranked, counts):
    top = ranked.groupby("request_id").head(10)
    discounts = 1 / np.log2(np.arange(2, 12))
    gain = top.hit * discounts[top.groupby("request_id").cumcount()]
    ideal = discounts.cumsum()[counts.clip(upper=10).to_numpy() - 1]
    dcg = gain.groupby(top.request_id).sum().reindex(counts.index, fill_value=0)
    hits = ranked[ranked.pos <= 100].groupby("request_id").hit.sum()
    return pd.DataFrame({"ndcg": dcg / ideal, "recall": hits.reindex(counts.index, fill_value=0) / counts})


def compare_weights(root):
    tuned, base = load_models(root / "models")
    dev = [labeled(root, hour) for hour in DEV]
    for weight in (0., .25, .50, .75, 1.):
        scores = []
        for rows, counts in dev:
            ranked = rank(rows, [tuned, base], (weight, 1 - weight))
            scores.extend(metrics(ranked, counts).ndcg)
        print(f"вес модели после подбора {weight:.2f} · NDCG@10 {np.mean(scores):.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    if args.compare:
        compare_weights(WORK)
        raise SystemExit
    models = load_models(train())
    hours = (*DEV, CONTROL) if (WORK / f"augmented_{CONTROL}.parquet").is_file() else DEV
    for hour in hours:
        print(hour, evaluate(WORK, hour, models).mean())
