"""Prepare cutoff-zero inputs and assemble checked submission files."""

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from time import perf_counter

import duckdb

from prepare_cached import MICROCATEGORIES


COLUMNS = ("request_id", "item_ids")
INT_IDS = re.compile(r"-?\d+(?: -?\d+){0,9}")


def parquet(db, query, path, params=()):
    partial = path.with_suffix(".partial")
    db.execute(f"COPY ({query}) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [*params, str(partial)])
    partial.replace(path)


def prepare(args):
    sys.path.insert(0, str(args.project.resolve() / "src"))
    import main

    started = perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    results = [args.out / f"{name}_0.parquet" for name in ("requests", "request_ids", "contacts", "baseline")]
    if any(path.exists() for path in results):
        raise ValueError(f"Use a fresh output directory for prepare: {args.out}")
    with main.connect(args.data, args.out / ".scratch") as db:
        db.execute("SET threads = ?", [args.threads])
        db.execute("SET memory_limit = '8GB'")
        db.execute("SET max_temp_directory_size = '12GB'")
        db.execute("SET preserve_insertion_order = false")
        main.prepare_snapshot(db, args.data, 0)
        db.execute(f"""
            CREATE TEMP TABLE production_requests AS
            SELECT row_number() OVER (ORDER BY request_id) AS request_id,
                   request_id AS external_id, requests.* EXCLUDE (request_id)
            FROM requests
            WHERE microcat_id IN {MICROCATEGORIES} AND region_id IS NOT NULL
        """)
        db.execute("""
            CREATE OR REPLACE TEMP TABLE requests AS
            SELECT * EXCLUDE (external_id) FROM production_requests
        """)
        db.execute("CREATE TEMP VIEW active_requests AS SELECT * FROM requests")
        parquet(db, "SELECT * FROM requests ORDER BY request_id", results[0])
        parquet(db, "SELECT request_id, external_id FROM production_requests ORDER BY request_id", results[1])
        main.prepare_contacts(db, 0)
        parquet(db, "SELECT * FROM contacts", results[2])
        main.prepare_candidates(db, 0, ("hybrid",))
        main.prepare_fallback(db)
        main.prepare_item_context(db, 0)
        request_count = main.prepare_batches(db)
        parts = []
        for start in range(0, max(1, request_count), main.BATCH_SIZE):
            main.set_batch(db, start)
            main.rank_batch(db, "hybrid", 100, extended=True)
            path = args.out / f"baseline_part_{start:09d}.parquet"
            parquet(db, """
                SELECT b.request_id, b.user_id, b.anchor_item_id, b.microcat_id, b.region_id,
                       r.* EXCLUDE (request_id)
                FROM ranked r JOIN batch b USING (request_id)
                ORDER BY request_id, position
            """, path)
            parts.append(path)
            print(f"baseline {min(start + main.BATCH_SIZE, request_count):,}/{request_count:,}", flush=True)
        parquet(db, "SELECT * FROM read_parquet(?)", results[3], ([str(p) for p in parts],))
        for path in parts:
            path.unlink()
    print(f"cutoff 0 · {request_count:,} requests · {perf_counter() - started:.1f} s", flush=True)


def expand(args):
    sys.path.insert(0, str(args.project.resolve() / "src"))
    import candidate_pool
    import enrich
    import main

    started = perf_counter()
    source = args.out / "retrieval_0.parquet"
    if not source.is_file():
        raise FileNotFoundError(source)
    shards = args.out / "expanded_parts"
    shards.mkdir(exist_ok=True)
    with main.connect(args.data, args.out / ".expansion_tmp") as db:
        db.execute("SET threads = ?", [args.threads])
        db.execute("SET memory_limit = '12GB'")
        db.execute("SET max_temp_directory_size = '20GB'")
        db.execute("SET preserve_insertion_order = false")
        candidate_pool.load_pool_inputs(db, main, 0, args.out)
        candidate_pool.prepare_support(db, 0)
        enrich.prepare_features(db, 0, export=True)
        candidate_pool.retrieval_input(db, source, materialize=False)
        print(f"source support · {perf_counter() - started:.1f} s", flush=True)
        db.read_parquet(str(args.out / "requests_0.parquet")).create_view("all_test_requests")
        db.read_parquet(str(args.out / "baseline_0.parquet")).create_view("all_test_baseline")
        total = db.execute("SELECT coalesce(max(request_id), 0) FROM all_test_requests").fetchall()[0][0]
        plan = dict(total=total, batch_size=args.batch_size, retrieval_bytes=source.stat().st_size)
        plan_path = shards / "plan.json"
        if plan_path.is_file() and json.loads(plan_path.read_text()) != plan:
            raise ValueError(f"Part plan differs: {plan_path}")
        plan_path.write_text(json.dumps(plan) + "\n")
        for start in range(0, total, args.batch_size):
            end = min(start + args.batch_size, total)
            path = shards / f"part_{start:09d}.parquet"
            if path.exists():
                continue
            for name in ("requests", "baseline"):
                db.execute(f"""
                    CREATE OR REPLACE VIEW {name} AS
                    SELECT * FROM all_test_{name} WHERE request_id > {start} AND request_id <= {end}
                """)
            candidate_pool.assemble_pool(db, None, {}, reuse_sources=True)
            parquet(db, f"SELECT * FROM ({enrich.enriched_query()}) ORDER BY request_id, position, item_id",
                    path, (0, main.HOUR))
            counts = db.execute("SELECT count(*), count(bm25_rank), count(rp3beta_rank), count(ease_rank) FROM pool").fetchall()[0]
            print(f"expanded {end:,}/{total:,} · {perf_counter() - started:.1f} s · rows/BM25/RP3beta/EASE={counts}", flush=True)
        (shards / "_SUCCESS").write_text(json.dumps(plan) + "\n")
    print(f"expanded · {perf_counter() - started:.1f} s", flush=True)


def align(args):
    """Rekey cutoff-zero features by known external request IDs before combining pools."""
    args.out.mkdir(parents=True, exist_ok=True)
    scratch = args.out / ".align_tmp"
    scratch.mkdir(exist_ok=True)
    source = sorted(str(path) for path in args.features_path.glob("part_*.parquet")) if args.features_path.is_dir() else [str(args.features_path)]
    if not source:
        raise ValueError(f"No feature parts under {args.features_path}")
    target = args.out / f"aligned_{args.family}_0.parquet"
    if target.exists():
        raise ValueError(f"Aligned features already exist: {target}")
    with duckdb.connect() as db:
        db.execute("SET threads = ?", [args.threads])
        db.execute("SET memory_limit = '5GB'")
        db.execute("SET temp_directory = ?", [str(scratch.resolve())])
        db.execute("SET max_temp_directory_size = '4GB'")
        parquet(db, """
            SELECT t.request_id, f.* EXCLUDE (request_id)
            FROM read_parquet(?) f
            JOIN read_parquet(?) s ON s.request_id = f.request_id
            JOIN read_parquet(?) t USING (external_id)
            ORDER BY t.request_id, f.position, f.item_id
        """, target, (source, str(args.source_map), str(args.request_map)))
        n, n_rows = db.execute("SELECT count(DISTINCT request_id),count(*) FROM read_parquet(?)", [str(target)]).fetchall()[0]
    print(f"{args.family} · {n:,} mapped requests · {n_rows:,} candidates · {target}", flush=True)


def production_inputs(args, family):
    if family in args.family_feature:
        return [args.family_feature[family]]
    if args.features_path:
        return [str(args.features_path)]
    if family == "baseline":
        return [str(args.out / "baseline_0.parquet")]
    if family == "expanded":
        directory = args.out / "expanded_parts"
        parts = sorted(str(path) for path in directory.glob("part_*.parquet"))
        if parts and (directory / "_SUCCESS").is_file():
            return parts
        raise ValueError("Expanded feature construction is incomplete")
    raise ValueError(f"Provide compatible features with --features-path for {family}")


def prediction_slice(db, config, qkeys, start, end, cache=None):
    import numpy as np
    from rank_experiment import Slice, prediction

    inputs, features, max_position, model = config
    cache_key = tuple(inputs), tuple(features), max_position
    if cache is not None and cache_key in cache:
        data = cache[cache_key]
        scores = -data.position if model is None else prediction(model, data.x)
        return data, scores
    columns = ", ".join('"' + f.replace('"', '""') + '"::FLOAT AS "' + f.replace('"', '""') + '"'
                        for f in features)
    feature_sql = f", {columns}" if columns else ""
    rows = db.execute(f"""
        SELECT request_id AS internal_id, item_id AS candidate_id, position AS original_position
               {feature_sql}
        FROM read_parquet(?)
        WHERE request_id > ? AND request_id <= ? AND position <= ?
        ORDER BY request_id, position, item_id
    """, [inputs, start, end, max_position]).fetchnumpy()
    request_ids = rows.pop("internal_id")
    ids = rows.pop("candidate_id")
    pos = rows.pop("original_position")
    queries = np.searchsorted(qkeys, request_ids)
    if len(queries) and (np.max(queries) >= len(qkeys) or not np.array_equal(qkeys[queries], request_ids)):
        raise ValueError("Candidate IDs are inconsistent with the production request map")
    x = np.empty((len(queries), len(features)), dtype=np.float32, order="F")
    for index, name in enumerate(features):
        x[:, index] = np.ma.filled(rows[name], np.nan)
    scores = -pos if model is None else prediction(model, x)
    data = Slice(0, qkeys, qkeys, np.ones(len(qkeys), dtype=np.int16), queries, ids, pos,
                 np.zeros(len(queries), dtype=np.uint8), np.zeros(len(queries), dtype=np.uint8), x)
    if cache is not None:
        cache[cache_key] = data
    return data, scores


def score(args):
    import numpy as np
    import rank_experiment
    from ensemble_experiment import apply_blend, build_union

    rank_experiment.THREADS = args.threads
    args.out.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    run = json.loads((args.run / "run.json").read_text())
    blend = "members" in run
    runs_root = args.runs_root or args.run.parents[1] / "runs"
    directories = [runs_root / name for name in run["members"]] if blend else [args.run]
    configs = []
    for directory in directories:
        member = json.loads((directory / "run.json").read_text())
        family, kind, features, k = (member[name] for name in ("family", "kind", "features", "k"))
        inputs = production_inputs(args, family)
        model = None if kind == "retrieval" else rank_experiment.load_model(
            rank_experiment.get_model_path(directory, kind), kind
        )
        configs.append((inputs, features, k, model))
    if blend and args.features_path and len({json.loads((d / "run.json").read_text())["family"] for d in directories}) > 1:
        raise ValueError("A shared --features-path can only be used for models from the same pool family")
    result = args.out / f"scored_{args.run.name}.csv"
    if result.exists():
        raise ValueError(f"Output has already been published: {result}")
    partial = result.with_suffix(".partial")
    scratch = args.out / ".scoring_tmp"
    scratch.mkdir(exist_ok=True)
    request_path = args.request_map or args.out / "request_ids_0.parquet"
    with duckdb.connect() as db, partial.open("w", encoding="utf-8", newline="") as stream:
        db.execute("SET threads = ?", [args.threads])
        db.execute("SET memory_limit = '6GB'")
        db.execute("SET temp_directory = ?", [str(scratch.resolve())])
        db.execute("SET max_temp_directory_size = '4GB'")
        db.read_parquet(str(request_path)).create_view("request_ids")
        request_ids = dict(db.execute("SELECT request_id, external_id FROM request_ids ORDER BY request_id").fetchall())
        qkeys = np.asarray(list(request_ids), dtype=np.int64)
        total = max(request_ids, default=0)
        output = csv.writer(stream, lineterminator="\n")
        output.writerow(COLUMNS)
        scored = 0
        for start in range(0, total, args.batch_size):
            end = min(start + args.batch_size, total)
            batch_keys = qkeys[(qkeys > start) & (qkeys <= end)]
            cache = {}
            batch = [prediction_slice(db, config, batch_keys, start, end, cache) for config in configs]
            if blend:
                data, signals = build_union([(d, values.astype(np.float32)) for d, values in batch])
                scores = apply_blend(data, signals, run["method"], run["weights"], run["rrf_constant"])
            else:
                data, scores = batch[0]
            if not len(scores):
                continue
            order = np.lexsort((data.item, data.position, -scores, data.query))
            changes = np.flatnonzero(data.query[order][1:] != data.query[order][:-1]) + 1
            for group in np.split(order, changes):
                external = request_ids[data.queries[data.query[group[0]]]]
                output.writerow((external, " ".join(map(str, data.item[group[:10]]))))
                scored += 1
            print(f"scored {end:,}/{total:,} · {perf_counter() - started:.1f} s", flush=True)
    partial.replace(result)
    print(f"{scored:,} scored requests · {result}", flush=True)


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if tuple(next(reader, ())) != COLUMNS:
            raise ValueError(f"Invalid header: {path}")
        for number, row in enumerate(reader, 2):
            if len(row) != 2 or not row[0] or (row[1] and INT_IDS.fullmatch(row[1]) is None):
                raise ValueError(f"Invalid row {number} in {path}")
            request_id, item_ids = row
            ids = [int(value) for value in item_ids.split()]
            if len(ids) != len(set(ids)):
                raise ValueError(f"Repeated item ID on row {number} in {path}")
            yield request_id, item_ids


def unique_csv(path):
    rows = {}
    for key, value in csv_rows(path):
        if key in rows:
            raise ValueError(f"Repeated request ID in {path}: {key}")
        rows[key] = value
    return rows


def merge(args):
    """Use scored requests as overrides and write the small CSV from the same rows."""
    args.out.mkdir(parents=True, exist_ok=True)
    paths = [args.out / name for name in ("answer.csv", "answer_extra.csv")]
    if any(path.exists() for path in paths):
        raise ValueError(f"Use a fresh output directory for merge: {args.out}")
    overrides = unique_csv(args.scored)
    with duckdb.connect() as db:
        small_ids = {row[0] for row in db.execute(
            "SELECT request_id FROM read_parquet(?)", [str(args.data / "requests.parquet")]
        ).fetchall()}
    seen_small = set()
    seen_large = set()
    replaced = 0
    replaced_small = 0
    replaced_groups = set(overrides)
    partials = [path.with_suffix(".partial") for path in paths]
    with partials[0].open("w", encoding="utf-8", newline="") as small_stream, partials[1].open(
        "w", encoding="utf-8", newline=""
    ) as large_stream:
        small = csv.writer(small_stream, lineterminator="\n")
        large = csv.writer(large_stream, lineterminator="\n")
        small.writerow(COLUMNS)
        large.writerow(COLUMNS)
        for request_id, base_items in csv_rows(args.fallback):
            if request_id in seen_large:
                raise ValueError(f"Repeated request ID in fallback: {request_id}")
            seen_large.add(request_id)
            item_ids = overrides.pop(request_id, base_items)
            # Keep fallback if the override output is incomplete for this request.
            if len(item_ids.split()) < len(base_items.split()):
                item_ids = base_items
            if item_ids != base_items:
                replaced += 1
                replaced_small += int(request_id in small_ids)
            large.writerow((request_id, item_ids))
            if request_id in small_ids:
                small.writerow((request_id, item_ids))
                seen_small.add(request_id)
    if overrides or seen_small != small_ids or partials[0].stat().st_size > 5_000_000:
        raise ValueError(f"Merge requirements failed: unmatched overrides={len(overrides)}, "
                         f"unmatched small={len(small_ids - seen_small)}, size={partials[0].stat().st_size}")
    for partial, path in zip(partials, paths):
        partial.replace(path)
    print(f"scored={len(replaced_groups):,} replaced={replaced:,} small_replaced={replaced_small:,}")


def check(args):
    started = perf_counter()
    output = args.out
    small = output / "answer.csv"
    large = output / "answer_extra.csv"
    if small.stat().st_size > 5_000_000:
        raise ValueError("answer.csv exceeds its 5,000,000-byte limit")
    scratch = output / ".validation_tmp"
    scratch.mkdir(exist_ok=True)
    with duckdb.connect() as db:
        db.execute("SET threads = ?", [args.threads])
        db.execute("SET memory_limit = '2GB'")
        db.execute("SET max_temp_directory_size = '2GB'")
        db.execute("SET temp_directory = ?", [str(scratch.resolve())])
        db.execute("SET preserve_insertion_order = false")
        for number, (path, pending) in enumerate(((small, "requests.parquet"), (large, "requests_extra.parquet"))):
            count = sum(1 for _ in csv_rows(path))
            name = f"answer_{number}"
            db.execute(f"""
                CREATE TEMP TABLE {name} AS
                SELECT request_id, coalesce(item_ids, '') AS item_ids
                FROM read_csv(?, header=true, columns={{'request_id': 'VARCHAR', 'item_ids': 'VARCHAR'}})
            """, [str(path)])
            db.read_parquet(str(args.data / pending)).create_view("expected", replace=True)
            invalid, missing, duplicates = db.execute(f"""
                SELECT (SELECT count(*) FROM {name} ANTI JOIN expected USING (request_id)),
                       (SELECT count(*) FROM expected ANTI JOIN {name} USING (request_id)),
                       (SELECT count(*) - count(DISTINCT request_id) FROM {name})
            """).fetchall()[0]
            if invalid or missing or duplicates:
                raise ValueError(f"{path}: unexpected={invalid}, missing={missing}, duplicate={duplicates}")
            print(f"{path.name} · {count:,} requests · {path.stat().st_size:,} bytes", flush=True)
        mismatched = db.execute("""
            SELECT count(*) FROM answer_0 a JOIN answer_1 b USING (request_id)
            WHERE a.item_ids <> b.item_ids
        """).fetchall()[0][0]
        if mismatched:
            raise ValueError(f"Different order or IDs in {mismatched} common requests")
        db.read_parquet(str(args.data / "catalog.parquet")).create_view("catalog")
        db.read_parquet(str(args.data / "history.parquet")).create_view("history")
        db.execute("""
            CREATE TEMP TABLE recs AS
            SELECT r.user_id, r.anchor_item_id, item_id::INTEGER AS item_id
            FROM answer_1 a JOIN expected r USING (request_id),
                 unnest(string_split(nullif(a.item_ids, ''), ' ')) AS t(item_id)
        """)
        metrics = db.execute("""
            SELECT count(*) AS total,
                   count(*) FILTER (WHERE r.item_id = r.anchor_item_id) AS anchor,
                   count(*) FILTER (WHERE i.item_id IS NULL) AS missing_item,
                   count(*) FILTER (WHERE a.item_id IS NULL OR a.microcat_id IS NULL OR a.region_id IS NULL
                                     OR a.microcat_id IS DISTINCT FROM i.microcat_id
                                     OR a.region_id IS DISTINCT FROM i.region_id) AS wrong_group
            FROM recs r LEFT JOIN catalog i ON i.item_id = r.item_id
            LEFT JOIN catalog a ON a.item_id = r.anchor_item_id
        """).fetchall()[0]
        contacted = db.execute("""
            SELECT count(*) FROM recs SEMI JOIN (
                SELECT user_id, item_id FROM history
                WHERE event_type = 'first_text_message' AND event_time_offset_us <= 0
            ) h USING (user_id, item_id)
        """).fetchall()[0][0]
        if any(metrics[1:]) or contacted:
            raise ValueError(f"Invalid suggestions: anchors={metrics[1]}, absent={metrics[2]}, "
                             f"wrong group={metrics[3]}, prior contacts={contacted}")
        short = db.execute("""
            SELECT count(*) FROM answer_1 WHERE len(string_split(nullif(item_ids, ''), ' ')) < 10 OR item_ids = ''
        """).fetchall()[0][0]
        print(f"{metrics[0]:,} valid recommendations · short={short} · {perf_counter() - started:.1f} s", flush=True)
    scratch.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "expand", "align", "score", "merge", "check"))
    parser.add_argument("--project", type=Path, help="directory containing main.py")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=3000)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--runs-root", type=Path)
    parser.add_argument("--features-path", type=Path)
    parser.add_argument("--family-feature", metavar="FAMILY=PATH", action="append", default=[])
    parser.add_argument("--family", choices=("baseline", "expanded", "augmented", "wider", "wider_latent"))
    parser.add_argument("--source-map", type=Path)
    parser.add_argument("--request-map", type=Path)
    parser.add_argument("--scored", type=Path)
    parser.add_argument("--fallback", type=Path)
    args = parser.parse_args()
    if args.threads < 1 or args.batch_size < 1:
        parser.error("--threads and --batch-size must be positive")
    if args.stage in {"prepare", "expand"} and args.project is None:
        parser.error("prepare and expand need --project")
    if args.stage == "align" and not (args.features_path and args.family and args.source_map and args.request_map):
        parser.error("align needs --features-path, --family, --source-map and --request-map")
    try:
        args.family_feature = dict(value.split("=", 1) for value in args.family_feature)
    except ValueError:
        parser.error("--family-feature format is FAMILY=PATH")
    if args.stage == "score" and args.run is None:
        parser.error("score needs --run")
    if args.stage == "merge" and (args.scored is None or args.fallback is None):
        parser.error("merge needs --scored and --fallback")
    {"prepare": prepare, "expand": expand, "align": align, "score": score, "merge": merge, "check": check}[args.stage](args)


if __name__ == "__main__":
    main()
