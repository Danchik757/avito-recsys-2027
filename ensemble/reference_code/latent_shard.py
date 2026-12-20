import argparse
from pathlib import Path
from time import perf_counter

from latent import (HOUR, connect, fit_als, fit_i2v, prepare_category, score_category,
                    select_categories, write_parquet)


def main():
    parser = argparse.ArgumentParser(description="Собрать исходные ALS и Skip-gram по одной категории")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hours", type=int, required=True)
    parser.add_argument("--index", type=int, choices=range(3), required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cutoff = args.hours * HOUR
    started = perf_counter()
    with connect(args.data, args.output / f"scratch_{args.index}") as db:
        db.execute("SET threads=3")
        for name in ("requests", "contacts", "wider"):
            db.read_parquet(str(args.reference / f"{name}_{args.hours}.parquet")).create_view(name)
        select_categories(db, cutoff)
        category, events = db.execute(
            "SELECT microcat_id,events FROM categories ORDER BY events DESC,microcat_id LIMIT 1 OFFSET ?",
            [args.index],
        ).fetchone()
        print(category, events, flush=True)
        prepare_category(db, category, cutoff)
        als = fit_als(db)
        print(f"ALS {perf_counter()-started:.1f}s", flush=True)
        item2vec = fit_i2v(db)
        print(f"Item2Vec {perf_counter()-started:.1f}s", flush=True)
        db.execute("CREATE TABLE latent_scores(request_id BIGINT,item_id BIGINT,als_score FLOAT,i2v_score FLOAT)")
        db.execute("CREATE TABLE latent_hits(request_id BIGINT,item_id BIGINT,source VARCHAR)")
        score_category(db, category, als, item2vec)
        file = args.output / f"features_{args.index}.parquet"
        staged = file.with_suffix(".tmp")
        write_parquet(db, "SELECT * FROM latent_scores", staged)
        staged.replace(file)
        print(f"{file} {perf_counter()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
