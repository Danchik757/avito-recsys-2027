"""Rebuild wider_latent K500 for public test requests in the experimental categories."""

import argparse
import sys
from pathlib import Path

import duckdb

from prepare_cached import MICROCATEGORIES
from server_export import parquet


def run(args):
    if args.out.exists():
        raise ValueError(f"Use a new output directory: {args.out}")
    args.out.mkdir(parents=True)
    scratch = args.out / ".prepare_tmp"
    scratch.mkdir()
    with duckdb.connect() as db:
        db.execute("SET threads = ?", [args.threads])
        db.execute("SET memory_limit = '5GB'")
        db.execute("SET temp_directory = ?", [str(scratch.resolve())])
        db.execute(f"""
            CREATE TEMP TABLE test_cohort AS
            SELECT * FROM read_parquet(?) WHERE microcat_id IN {MICROCATEGORIES}
        """, [str(args.cached / "requests_0.parquet")])
        parquet(db, "SELECT * FROM test_cohort ORDER BY request_id", args.out / "requests_0.parquet")
        parquet(db, "SELECT a.* FROM read_parquet(?) a SEMI JOIN test_cohort USING (request_id)",
                args.out / "alt_rich_0.parquet", (str(args.cached / "alt_rich_0.parquet"),))
        parquet(db, "SELECT c.* FROM read_parquet(?) c SEMI JOIN test_cohort USING (user_id)",
                args.out / "contacts_0.parquet", (str(args.cached / "contacts_0.parquet"),))
        parquet(db, "SELECT NULL::BIGINT request_id, NULL::BIGINT item_id WHERE false", args.out / "labels_0.parquet")
    sys.path.insert(0, str(args.reference_code.resolve()))
    import main

    base_connect = main.connect

    def connect(data_dir, destination):
        db = base_connect(data_dir, destination)
        db.execute("SET threads = ?", [args.threads])
        db.execute("SET memory_limit = '9GB'")
        db.execute("SET max_temp_directory_size = '12GB'")
        return db

    main.connect = connect
    from wide import run as wider
    from latent import run as latent

    wider(0, args.data, args.out)
    latent(0, args.data, args.out, join_wider=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "cached", "reference-code", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
