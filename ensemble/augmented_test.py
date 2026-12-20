"""Build the augmented pool for official test requests within the evaluated microcategories."""

import argparse
import sys
from pathlib import Path

import duckdb

from server_export import parquet


def run(args):
    if args.out.exists():
        raise ValueError(f"Use a fresh output directory: {args.out}")
    args.out.mkdir(parents=True)
    scratch = args.out / ".scratch_mapping"
    scratch.mkdir()
    with duckdb.connect() as db:
        db.execute("SET threads = ?", [args.threads])
        db.execute("SET memory_limit = '5GB'")
        db.execute("SET temp_directory = ?", [str(scratch.resolve())])
        db.execute("SET max_temp_directory_size = '5GB'")
        db.execute("""
            CREATE TEMP TABLE ids AS
            SELECT p.request_id AS production_id,s.request_id
            FROM read_parquet(?) p JOIN read_parquet(?) s USING (external_id)
        """, [str(args.production / "request_ids_0.parquet"), str(args.request_map)])
        for name in ("requests", "baseline", "retrieval"):
            parquet(db, """
                SELECT i.request_id,r.* EXCLUDE (request_id)
                FROM read_parquet(?) r JOIN ids i ON r.request_id=i.production_id
                ORDER BY i.request_id
            """, args.out / f"{name}_0.parquet", (str(args.production / f"{name}_0.parquet"),))
    sys.path.insert(0, str(args.project.resolve() / "src"))
    import candidate_pool
    import main

    with main.connect(args.data, args.out / ".scratch_pool") as db:
        db.execute("SET threads = ?", [args.threads])
        db.execute("SET memory_limit = '9GB'")
        db.execute("SET max_temp_directory_size = '12GB'")
        db.execute("SET preserve_insertion_order = false")
        candidate_pool.expand(db, main, 0, args.out, legacy_path=args.reference / "wider_0.parquet",
                              require_retrieval=True, only_legacy=True, targets=False)
        reference = args.reference / "wider_latent_0.parquet"
        features = [name for name, *_ in db.execute("DESCRIBE FROM read_parquet(?)", [str(reference)]).fetchall()
                    if not name.endswith("_id") and name not in {"target", "n", "label"}]
        projection = ", ".join(f'l."{name}" AS "ref_{name}"' for name in features)
        parquet(db, f"""
            SELECT e.*, {projection}
            FROM read_parquet(?) e LEFT JOIN read_parquet(?) l USING (request_id,item_id)
            ORDER BY e.request_id,e.position
        """, args.out / "augmented_0.parquet", (str(args.out / "expanded_legacy_0.parquet"), str(reference)))
    print(args.out / "augmented_0.parquet", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "project", "production", "request-map", "reference", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
