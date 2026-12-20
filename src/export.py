import argparse
import csv
import fcntl
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import duckdb
import numpy as np
from catboost import CatBoost

from enrich import enriched_query, prepare_features
from main import (
    HOUR, connect, prepare_candidates, prepare_contacts, prepare_fallback,
    prepare_item_context, prepare_snapshot, rank_batch,
)
from retrieve_new import merge_batch, prepare_graph as prepare_base_graph, retrieve_batch
import full_graph
import full_wide
import latent_export
from merge import merge_answers, read_submitted


SOURCE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = SOURCE_DIR.parent / "model.cbm"


def feature_sql(names):
    columns = []
    for name in names:
        quoted = '"' + name.replace('"', '""') + '"'
        columns.append(f"{quoted}::FLOAT AS {quoted}")
    return ", ".join(columns)


def prepare(db, data_dir):
    started = perf_counter()
    prepare_snapshot(db, data_dir, 0)
    # Батчи идут по соседним группам, CSV сортируется по внешним ID.
    db.execute("""
        CREATE TEMP TABLE request_ids AS
        SELECT request_id AS external_id, row_number() OVER (
            ORDER BY microcat_id, region_id, request_id
        )::INT AS request_id
        FROM requests
    """)
    db.execute("""
        CREATE OR REPLACE TEMP TABLE requests AS
        SELECT i.request_id,r.* EXCLUDE (request_id)
        FROM requests r JOIN request_ids i ON i.external_id=r.request_id
        ORDER BY i.request_id
    """)
    db.execute("CREATE TEMP VIEW active_requests AS SELECT * FROM requests")
    latent = latent_export.prepare(db, cutoff=0)
    print(f"Латентные факторы · {perf_counter() - started:.1f} с", flush=True)
    prepare_contacts(db, 0)
    prepare_candidates(db, 0, ("hybrid",))
    prepare_fallback(db)
    prepare_item_context(db, 0)
    prepare_features(db, 0, export=True)
    prepare_base_graph(db, 0)
    for table in ("anchors", "seed_items", "graph_groups"):
        db.execute(f"DROP TABLE IF EXISTS {table}")
    print(f"Индексы базового пула · {perf_counter() - started:.1f} с", flush=True)

    full_wide.prepare_location_sources(db, 0)
    full_graph.prepare_graph(db, 0)
    print(f"Все индексы · {perf_counter() - started:.1f} с", flush=True)
    return latent


def make_pool(db, start, end, latent):
    db.execute("""
        CREATE OR REPLACE TEMP TABLE batch AS
        SELECT * FROM requests WHERE request_id >= $1 AND request_id < $2
    """, [start, end])

    rank_batch(db, "hybrid", 100, extended=True)
    db.execute("""
        CREATE OR REPLACE TEMP VIEW pool AS
        SELECT a.*, b.user_id, b.anchor_item_id, b.microcat_id, b.region_id
        FROM ranked a JOIN batch b USING (request_id)
    """)
    retrieve_batch(db)
    merge_batch(db)
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE alt_rich AS
        {enriched_query("alternative")}
    """, [0, HOUR])
    for table in ("graph", "graph_top", "selected", "batch_seeds", "ranked", "short", "page"):
        db.execute(f"DROP TABLE IF EXISTS {table}")

    full_graph.rank_batch(db)
    graph_columns = [row[0] for row in db.execute("DESCRIBE wide_graph").fetchall()]
    full_wide.build_sources(db)
    full_wide.fuse(db)
    db.execute("DROP TABLE source_rows")
    db.execute(f"""
        CREATE OR REPLACE TEMP TABLE wider_batch AS
        {full_wide.prepare_output(db, graph_columns)}
    """, [0, HOUR])
    for table in ("alt_rich", "wide_graph", "wider", "deficient", "fallback_page"):
        db.execute(f"DROP TABLE IF EXISTS {table}")

    db.execute("CREATE OR REPLACE TEMP VIEW latent_candidates AS SELECT * FROM wider_batch")
    latent_export.score(db, latent, candidates="latent_candidates", output="latent_scores")
    db.execute("""
        CREATE OR REPLACE TEMP VIEW prediction_pool AS
        SELECT w.*,s.als_score,s.i2v_score
        FROM wider_batch w LEFT JOIN latent_scores s USING (request_id,item_id)
    """)


def predict(db, model, names):
    rows = db.execute(f"""
        SELECT request_id,item_id,position AS original_position,{feature_sql(names)}
        FROM prediction_pool WHERE position<=100
        ORDER BY request_id,position,item_id
    """).fetchnumpy()
    ids = rows["request_id"]
    if not len(ids):
        return {}
    x = np.empty((len(ids), len(names)), dtype=np.float32)
    for index, name in enumerate(names):
        x[:, index] = np.ma.filled(rows[name], np.nan)
    scores = model.predict(x, prediction_type="RawFormulaVal", thread_count=4)
    order = np.lexsort((rows["item_id"], rows["original_position"], -scores, ids))
    ordered = ids[order]
    boundaries = np.flatnonzero(ordered[1:] != ordered[:-1]) + 1
    return {
        int(ids[idx[0]]): " ".join(map(str, rows["item_id"][idx[:10]]))
        for idx in np.split(order, boundaries)
    }


def stamp(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def module_sources():
    names = ("export.py", "full_graph.py", "full_wide.py", "main.py", "enrich.py",
             "retrieve_new.py", "latent.py", "latent_export.py")
    return [SOURCE_DIR / name for name in names]


def checkpoint(args, model_path):
    work = args.output_dir / ".full_progress"
    work.mkdir(parents=True, exist_ok=True)
    signature = dict(
        model=hashlib.sha256(model_path.read_bytes()).hexdigest(),
        inputs={name: stamp(args.data_dir / f"{name}.parquet") for name in
                ("catalog", "history", "requests_extra", "requests")},
        batch_size=args.batch_size,
        code={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
              for path in module_sources()},
    )
    manifest = work / "run.json"
    if manifest.is_file():
        if json.loads(manifest.read_text()) != signature:
            raise ValueError(f"{work} принадлежит другому запуску. Укажите новый --output-dir")
    else:
        if any(work.glob("part_*.csv")):
            raise ValueError(f"В {work} найдены результаты без параметров запуска")
        temporary = work / "run.tmp"
        temporary.write_text(json.dumps(signature, sort_keys=True), encoding="utf-8")
        temporary.replace(manifest)
    return work


def save_batch(db, path, result):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerows(
            (external, result.get(key, ""))
            for key, external in db.execute("""
                SELECT i.request_id,i.external_id FROM request_ids i
                SEMI JOIN batch USING (request_id) ORDER BY i.request_id
            """).fetchall()
        )
    temporary.replace(path)


def run_batch(db, start, end, latent, model, names, path):
    try:
        make_pool(db, start, end, latent)
        save_batch(db, path, predict(db, model, names))
    except duckdb.OutOfMemoryException:
        if end - start <= 100:
            raise
        midpoint = (start + end) // 2
        print(f"Батч {start:,}–{end - 1:,} разделён из-за лимита памяти", flush=True)
        with TemporaryDirectory(dir=path.parent, prefix="split_") as temporary:
            work = Path(temporary)
            left, right = work / "left.csv", work / "right.csv"
            run_batch(db, start, midpoint, latent, model, names, left)
            run_batch(db, midpoint, end, latent, model, names, right)
            combined = work / path.name
            with combined.open("wb") as stream:
                for part in (left, right):
                    with part.open("rb") as source:
                        shutil.copyfileobj(source, stream)
            combined.replace(path)
    finally:
        for table in ("wider_batch", "latent_scores"):
            db.execute(f"DROP TABLE IF EXISTS {table}")


def finish(data_dir, output_dir, parts, submitted=None):
    with TemporaryDirectory(dir=output_dir) as temporary, duckdb.connect() as db:
        stage = Path(temporary)
        db.execute("SET memory_limit = '768MB'")
        db.execute("SET temp_directory = ?", [str(stage / "scratch")])
        db.execute("SET max_temp_directory_size = '1GB'")
        db.execute("SET preserve_insertion_order = false")
        db.execute("""
            CREATE TEMP TABLE predictions AS
            SELECT request_id,coalesce(item_ids,'') AS item_ids FROM read_csv(
                $1,header=false,columns={'request_id':'VARCHAR','item_ids':'VARCHAR'}
            )
        """, [[str(path) for path in parts]])
        expected = db.execute("""
            SELECT count(*) FROM read_parquet(?)
        """, [str(data_dir / "requests_extra.parquet")]).fetchone()[0]
        total, unique = db.execute("SELECT count(*),count(DISTINCT request_id) FROM predictions").fetchone()
        if total != expected or unique != expected:
            raise ValueError(f"Получено {total} строк и {unique} запросов из {expected}")
        full, small = stage / "answer_extra.csv", stage / "answer.csv"
        db.execute("COPY (SELECT * FROM predictions ORDER BY request_id) TO ? (FORMAT CSV,HEADER)", [str(full)])
        if submitted is not None:
            merge_answers(full, submitted, data_dir, output_dir)
            return
        db.execute("""
            COPY (
                SELECT p.* FROM predictions p SEMI JOIN read_parquet($1) r USING (request_id)
                ORDER BY request_id
            ) TO $2 (FORMAT CSV,HEADER)
        """, [str(data_dir / "requests.parquet"), str(small)])
        expected_small, actual_small = db.execute("""
            SELECT (SELECT count(*) FROM read_parquet($1)),(SELECT count(*) FROM read_csv($2))
        """, [str(data_dir / "requests.parquet"), str(small)]).fetchone()
        if small.stat().st_size > 5_000_000 or expected_small != actual_small:
            raise ValueError("answer.csv не соответствует числу запросов или лимиту размера")
        full.replace(output_dir / full.name)
        small.replace(output_dir / small.name)


def run(args):
    started = perf_counter()
    model_path = args.model_path
    if not model_path.is_file():
        raise SystemExit(f"Файл модели не найден: {model_path}")
    if args.submitted is not None:
        from extract import ANSWER_SHA256

        read_submitted(args.submitted, args.data_dir / "requests.parquet", ANSWER_SHA256)
    model = CatBoost().load_model(str(model_path))
    names = tuple(model.feature_names_)
    work = checkpoint(args, model_path)
    with (work / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Экспорт уже использует {work}") from None
        for stale in (*work.glob("dbspill_*"), *work.glob("split_*")):
            if stale.is_dir():
                shutil.rmtree(stale)
        export_batches(args, work, model, names, started)


def export_batches(args, work, model, names, started):
    with duckdb.connect() as db:
        total = db.execute("SELECT count(*) FROM read_parquet(?)", [
            str(args.data_dir / "requests_extra.parquet")
        ]).fetchone()[0]
    batches = [
        (start, min(total + 1, start + args.batch_size), work / f"part_{start:07d}.csv")
        for start in range(1, total + 1, args.batch_size)
    ]
    pending = [(start, end, part) for start, end, part in batches if not part.is_file()]
    print(f"Батчи · готово {len(batches) - len(pending)}/{len(batches)}", flush=True)
    if pending:
        with TemporaryDirectory(dir=work, prefix="dbspill_") as temporary, connect(args.data_dir, Path(temporary)) as db:
            db.execute("SET memory_limit = ?", [f"{args.memory_mb}MB"])
            db.execute("SET max_temp_directory_size = ?", [f"{args.temp_mb}MB"])
            db.execute("SET preserve_insertion_order = false")
            latent = prepare(db, args.data_dir)
            for start, end, part in pending:
                run_batch(db, start, end, latent, model, names, part)
                print(f"Батч {start:,}–{end - 1:,} · {perf_counter() - started:.1f} с", flush=True)
    finish(args.data_dir, args.output_dir, [part for _, _, part in batches], args.submitted)
    print(f"Готово · {perf_counter() - started:.1f} с", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Ранжирование и экспорт рекомендаций")
    parser.add_argument("--data-dir", type=Path, default=Path("public_dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--submitted", type=Path, help="Отправленный малый CSV для согласования общих строк")
    parser.add_argument("--batch-size", type=int, default=2_000)
    parser.add_argument("--memory-mb", type=int, default=7800)
    parser.add_argument("--temp-mb", type=int, default=3500)
    args = parser.parse_args()
    if min(args.batch_size, args.memory_mb, args.temp_mb) <= 0:
        parser.error("Размеры батча, памяти и временных файлов должны быть положительными")
    run(args)


if __name__ == "__main__":
    main()
